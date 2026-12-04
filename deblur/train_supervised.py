"""ネットワークの学習（比較手法・提案手法の予測ネットワーク・劣化の推定）。最適化の設定と GPU の共有の仕組みを共通にする。

model.arch の種類（deblur.models.TASKS）で損失が変わる:
- "direct"（nafnet, restormer）: ボケ画像から鮮明な画像を直接出力する。損失は L1。
- "diffusion"（cold_unet, cold_nafnet）: 時刻 t を条件に x̂0 を予測する（BlurringDiffusion.p_losses。損失は diffusion.loss_type）。
  cold_unet を optimizer=adam・lr 一定・batch 1 で学習すると deblur.train（元実装の学習）と同じ計算になる。
- "estimator": 劣化画像から t/(T−1) と雑音の標準偏差/0.05 を推定する（L1）。入力は 8bit に量子化する（テスト画像は 8bit で保存されているため）。
- "cond_ddpm"（cond_ddpm_nafnet）: ボケ画像を条件にした DDPM（比較手法、deblur.ddpm）。劣化は他と同じで、
  雑音の拡散の時刻は別に一様に選び、ε の予測の MSE を最小にする。train.ema_decay > 0 なら重みの EMA も保存する。

劣化はどれも同じ: 時刻 t を {0, …, T−1} から一様に選び、σ_t（0.02〜2.0）のガウシアンボケ（カーネル 101、reflect）と
ガウスノイズ（標準偏差は diffusion.train_noise_mode。scaled_t: 0.05·t/T、uniform: U(0, 0.05)）を加える。
diffusion.kind=motion では、ガウシアンの代わりに長さ ℓ_t の直線の動きボケ（向きは一様乱数）にする（2026-10-11）。
推定ネットワークは向き（cos 2θ, sin 2θ）も出力する（model.kwargs.out_dim=4）。

GPU の共有:
- train.gpu_memory_fraction で GPU メモリの上限を決める。
- train.pause_file（既定 runs/PAUSE_TRAINING）を作ると、次の区切りで途中経過を保存し、GPU メモリを解放して待つ。
  ファイルを消すと再開する。`touch runs/PAUSE_TRAINING` / `rm runs/PAUSE_TRAINING`
- 中断しても --resume runs/<id> で途中から再開できる（エポックの途中から）。

例:
    python -m deblur.train_supervised --config configs/nafnet.yaml
    python -m deblur.train_supervised --config configs/nafnet.yaml --set train.epochs=1 train.max_steps_per_epoch=5
    python -m deblur.train_supervised --resume runs/<id>_nafnet
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from deblur.config import ExperimentConfig, load_config
from deblur.data import ImageFolderDataset
from deblur.ddpm import ConditionalDDPM
from deblur.diffusion import BlurringDiffusion, MotionDiffusion, build_diffusion
from deblur.fewstep import RDDM, indi_loss
from deblur.models import build_model, task_of
from deblur.models.estimator import NOISE_SCALE
from deblur.run_dir import REPO_ROOT, create_run_dir
from deblur.seed import seed_worker, set_seed

PAUSE_CHECK_EVERY = 20  # ステップ
PERCEPTUAL_WEIGHT = 0.1  # 知覚的な損失の NAFNet（nafnet_perceptual）の L1 ＋ w·LPIPS（VGG）の w
_LPIPS_NET = None


def _lpips(device):
    """学習の損失用の LPIPS（VGG、評価の AlexNet とは別。重みは固定）。"""
    global _LPIPS_NET
    if _LPIPS_NET is None:
        import lpips

        _LPIPS_NET = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
        for p in _LPIPS_NET.parameters():
            p.requires_grad_(False)
    return _LPIPS_NET


def make_optimizer(cfg: ExperimentConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    if cfg.train.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            betas=(0.9, cfg.train.adam_beta2),
        )
    return torch.optim.Adam(model.parameters(), lr=cfg.train.lr)


def lr_at(cfg: ExperimentConfig, step: int, total: int) -> float:
    if cfg.train.lr_schedule == "cosine":
        return cfg.train.min_lr + 0.5 * (cfg.train.lr - cfg.train.min_lr) * (
            1 + math.cos(math.pi * step / total)
        )
    return cfg.train.lr


def save_state(
    path: Path, model, optimizer, epoch: int, step_in_epoch: int, global_step: int, ema=None
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "ema": None if ema is None else ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
        },
        path,
    )


def compute_loss(
    task: str,
    model: torch.nn.Module,
    d: BlurringDiffusion,
    x: torch.Tensor,
    t: torch.Tensor,
    ddpm: ConditionalDDPM | None = None,
) -> torch.Tensor:
    """1 バッチの損失。"""
    if task == "diffusion":
        return d.p_losses(model, x, t)
    with torch.no_grad():
        motion = isinstance(d, MotionDiffusion)
        if motion:
            theta = d.sample_theta(x.shape[0])
        std = d.training_noise_std(t)
        y = d.blur(x, t) + torch.randn_like(x) * std
    if task == "direct":
        return F.l1_loss(model(y), x)
    if task == "direct_lpips":
        out = model(y)
        return F.l1_loss(out, x) + PERCEPTUAL_WEIGHT * _lpips(x.device)(out.clamp(-1, 1), x).mean()
    if task == "indi":
        return indi_loss(model, x, y)
    if task == "rddm":
        return ddpm.loss(model, x, y)
    if task == "cond_ddpm":
        return ddpm.p_losses(model, x, y)
    # estimator: 8bit に量子化した入力から t と雑音の量を推定する
    y = torch.round((y.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1
    tn = t.float() / (d.num_timesteps - 1)
    target = torch.stack([tn, std.view(-1) / NOISE_SCALE], dim=1)
    if not motion:
        return F.l1_loss(model(y), target)
    # 動きボケ: 向き（180° 周期なので 2θ の cos・sin）も推定する。短い動きでは向きが決まらないので長さで重み付け
    out = model(y)
    ang = torch.stack([torch.cos(2 * theta), torch.sin(2 * theta)], dim=1)
    w = tn.view(-1, 1)
    return F.l1_loss(out[:, :2], target) + (w * (out[:, 2:4] - ang).abs()).mean()


def train(cfg: ExperimentConfig, run_dir: Path | None = None) -> Path:
    resume = run_dir is not None
    set_seed(cfg.seed, cfg.deterministic)
    device = torch.device("cuda")
    if cfg.train.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(cfg.train.gpu_memory_fraction)
    if run_dir is None:
        run_dir = create_run_dir(cfg)
        (run_dir / "checkpoints").mkdir()
    ckpt_dir = run_dir / "checkpoints"
    pause_file = REPO_ROOT / cfg.train.pause_file
    print(f"Run dir: {run_dir}\n一時停止: {pause_file} を作ると停止、消すと再開")

    # 全画像をメモリに置き、作業プロセスは使わない（並行して複数の学習を走らせても WSL のメモリが足りるように）。
    # 画像の順番は generator だけで決まるので、作業プロセスの数によらず同じ
    dataset = ImageFolderDataset(
        cfg.data.train_dir,
        cfg.data.img_size,
        cfg.data.train_list,
        preload=cfg.data.preload,
        keep_aspect=cfg.data.keep_aspect,
        augment=cfg.data.augment,
        seed=cfg.seed,
        channels=cfg.data.in_channels,
        resize_short_max=cfg.data.resize_short_max,
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=True,
    )
    steps_per_epoch = len(loader)
    if cfg.train.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.train.max_steps_per_epoch)
    total = steps_per_epoch * cfg.train.epochs
    print(f"学習画像: {len(dataset)} 枚、{steps_per_epoch} ステップ/エポック、計 {total} ステップ")

    task = task_of(cfg.model.arch)
    model = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(device)
    print(
        f"arch: {cfg.model.arch}（{task}）、パラメータ数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
    )
    if cfg.train.init_from and not resume:
        # 既存の run の重みから始める（形の合う層だけ）。知覚的な損失の NAFNet は直接回帰の NAFNet から始める
        src = torch.load(REPO_ROOT / cfg.train.init_from / "checkpoints/last.pt", map_location=device, weights_only=True)
        own = model.state_dict()
        ok = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(ok, strict=False)
        print(f"初期の重み: {cfg.train.init_from}（{len(ok)}/{len(own)} 個の値を読み込み）")
    optimizer = make_optimizer(cfg, model)
    d = build_diffusion(cfg.diffusion, device)
    ddpm = None
    if task == "cond_ddpm":
        dc = cfg.diffusion
        ddpm = ConditionalDDPM(dc.ddpm_timesteps, dc.ddpm_beta_start, dc.ddpm_beta_end, device)
    if task == "rddm":
        ddpm = RDDM(cfg.diffusion.ddpm_timesteps, device)
    ema = None
    if cfg.train.ema_decay > 0:
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.train.ema_decay)
        )
    start_epoch, skip_steps, global_step = 0, 0, 0
    log_path = run_dir / "train_log.csv"
    state_path = ckpt_dir / "resume.pt"
    if resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        if ema is not None and st.get("ema") is not None:
            ema.load_state_dict(st["ema"])
        optimizer.load_state_dict(st["optimizer"])
        start_epoch, skip_steps, global_step = st["epoch"], st["step_in_epoch"], st["global_step"]
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state_all(st["rng_cuda"])
        print(f"再開: epoch {start_epoch} の {skip_steps} ステップ目から")
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "loss", "seconds"])

    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        t0 = time.time()
        losses: list[float] = []
        for step, x in enumerate(
            tqdm(loader, total=steps_per_epoch, desc=f"epoch {epoch}", leave=False)
        ):
            if step >= steps_per_epoch:
                break
            if epoch == start_epoch and step < skip_steps:
                continue  # 再開時: 途中まで済んだステップを飛ばす（データの順番は同じ乱数で決まる）
            if step % PAUSE_CHECK_EVERY == 0 and pause_file.exists():
                save_state(state_path, model, optimizer, epoch, step, global_step, ema)
                model.cpu()
                optimizer.state.clear()
                torch.cuda.empty_cache()
                print(f"⏸ 一時停止（{pause_file} を消すと再開）", flush=True)
                while pause_file.exists():
                    time.sleep(30)
                st = torch.load(state_path, map_location=device, weights_only=False)
                model.to(device)
                optimizer = make_optimizer(cfg, model)
                optimizer.load_state_dict(st["optimizer"])
                print("▶ 再開", flush=True)
            x = x.to(device)
            t = torch.randint(0, cfg.diffusion.num_timesteps, (x.shape[0],), device=device)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(cfg, global_step, total)
            optimizer.zero_grad()
            loss = compute_loss(task, model, d, x, t, ddpm)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            losses.append(loss.item())
            global_step += 1
        elapsed = time.time() - t0
        mean_loss = sum(losses) / max(len(losses), 1)
        print(f"Epoch {epoch} | loss {mean_loss:.5f} | {elapsed:.1f}s", flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{mean_loss:.6f}", f"{elapsed:.1f}"])
        torch.save(model.state_dict(), ckpt_dir / "last.pt")
        if ema is not None:
            torch.save(ema.module.state_dict(), ckpt_dir / "ema_last.pt")
        if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs - 1:
            torch.save(model.state_dict(), ckpt_dir / f"epoch_{epoch:03d}.pt")
            if ema is not None:
                torch.save(ema.module.state_dict(), ckpt_dir / f"ema_{epoch:03d}.pt")
        save_state(state_path, model, optimizer, epoch + 1, 0, global_step, ema)
    print(f"✅ 学習完了: {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", help="YAML 設定ファイル")
    ap.add_argument("--resume", type=Path, help="途中から再開する runs/<id>")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    if args.resume:
        train(load_config(args.resume / "config.yaml", args.set), args.resume)
    else:
        train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
