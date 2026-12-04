"""256×256 のカラーで、λ が効く条件と、RL-DC が想定外のボケ・雑音で効くかを確かめる（2026-12-02、研究メモ §97、ユーザーの依頼）。

§93 で、256×256 では検証用の画像で選び直すと τ = 0.03（λ = 1）・RL-DC なしになり、提案手法は元の Cold Diffusion と同じだった。
λ は「持ち越した雑音が画像の構造に対して強いとき」に効く（§73）ので、次の 2 つを確かめる。

part lam  λ: 構造に対する雑音の強さを 100×100 とそろえた雑音（100×100 の雑音 n → 256 で 2.56·n）。高い雑音でも学習したモデル
          （configs/{estimator,cold_nafnet}_color_hr256_n024.yaml、雑音 0.24 まで）で、λ = 1（元の Cold Diffusion）と、
          検証用の画像（val_eqnoise0.02・val_eqnoise0.02_sigma1.0）で選んだ τ の λ を比べる。テストは edd_eqnoise{0.02,0.05,0.1}（97 枚）。
part lam_std  lam と同じ集合・手順で、雑音 0.05 までしか学習していない通常の 256 のモデル（configs/*_color_hr256.yaml）を使う
          （ユーザーの指摘 2026-12-02: 高い雑音で学習したモデルは予測ネットワーク自体が雑音に強く、λ の出番が無い可能性がある）。
part rl   RL-DC: 256 のモデル（configs/*_color_hr256.yaml、雑音 0.05 まで、ボケは 100×100 換算で σ ≤ 4.0）で、想定外の劣化に RL-DC を使う。
          集合（97 枚、100×100 換算の値）: 学習外の強いボケ σ = 4.5・5.0（雑音 0.02）、学習外の雑音 0.1・0.15、ポアソン（ピーク 300・1000）、
          直線の動きボケ 5・9・13 画素（256 では 2.56 倍、向きは画像ごとに乱数、雑音 0.02）。
          方法: RL-DC なし（256 で選んだ τ = 0.03）、推定した等方ガウシアンの PSF の RL-DC（α = 0.1・0.5）、真の PSF の RL-DC（α = 0.1・0.5。ボケの集合だけ）。
評価: 端の 20 画素を除いた中央 216×216 の RGB で PSNR / SSIM / LPIPS（§93 と同じ）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-02_hr256_lambda_rldc.py --part data|lam|rl [--smoke]
出力: derived/hr256/...、results/hr256_lambda_rldc/{lam,rl}{,_smoke}.json、results/hr256_lambda_rldc_2026-12-02.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import read_file_list  # noqa: E402

DATA = ROOT / "derived/hr256"
OUT = ROOT / "results/hr256_lambda_rldc"
REPORT = ROOT / "results/hr256_lambda_rldc_2026-12-02.md"
SIZE, SCALE = 256, 2.56
EPS = 1e-6
N_RL = 10
KM = 81  # 動きボケのカーネルの大きさ（13 画素 × 2.56 = 33 画素が入る）
MOTION = (5, 9, 13)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def motion_kernel(length: float, theta: float, size: int = KM) -> np.ndarray:
    k = np.zeros((size, size))
    c0 = size // 2
    for s in np.linspace(-length / 2, length / 2, 800):
        x, y = c0 + s * math.cos(theta), c0 + s * math.sin(theta)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                k[y0 + dy, x0 + dx] += wy * wx
    return k / k.sum()


def gauss_kernel(sigma: float, size: int = 101) -> np.ndarray:
    r = np.arange(size) - size // 2
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma**2))
    return g / g.sum()


def conv_rgb(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) を色ごとに同じ PSF k（(K,K)）で畳み込む（reflect パディング）。"""
    p = k.shape[-1] // 2
    kk = k.to(x)[None, None].expand(x.shape[1], 1, -1, -1)
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), kk, groups=x.shape[1])


def edd_sweep(hd) -> list[Path]:
    stems = [
        Path(s.strip()).stem
        for s in (ROOT / "splits/edd_sweep.txt").read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]
    return [hd.EDD / f"{s}.jpg" for s in stems]


def data() -> None:
    hd = _load("hd", "2026-11-28_hires_data.py")
    hd.OUT, hd.SIZE, hd.SCALE = DATA, SIZE, SCALE
    sweep = edd_sweep(hd)
    val = [
        p
        for p in read_file_list(hd.VAL_SRC, ROOT / "splits/val.txt")
        if min(Image.open(p).size) >= SIZE
    ][:40]
    note = "256×256（experiments/2026-12-02_hr256_lambda_rldc.py、§97）。"
    for n in (0.02, 0.05, 0.1):  # 構造に対する雑音を 100×100 とそろえる（2.56 倍）
        hd.make(
            f"edd_eqnoise{n}",
            sweep,
            2.0,
            round(n * SCALE, 4),
            note + f"100×100 の雑音 {n} と同じ強さ（{n * SCALE:.4f}）。",
        )
    hd.make(
        "val_eqnoise0.02", val, 2.0, round(0.02 * SCALE, 4), note + "val の 40 枚、σ = 2.0 相当。"
    )
    hd.make(
        "val_eqnoise0.02_sigma1.0",
        val,
        1.0,
        round(0.02 * SCALE, 4),
        note + "val の 40 枚、σ = 1.0 相当。",
    )
    for s in (
        4.5,
        5.0,
        6.0,
        7.0,
    ):  # 6.0・7.0 は上限（4.0 相当）を 50 % 以上超える（2026-12-02 追加、100×100 の σ = 3.0 と同じ度合い）
        hd.make(f"edd_sigma{s}", sweep, s, 0.02, note + "学習の範囲（σ ≤ 4.0 相当）を超えるボケ。")
    for n in (0.1, 0.15):
        hd.make(f"edd_noise{n}", sweep, 2.0, n, note + "学習の範囲（≤ 0.05）を超える雑音。")
    for pk in (300.0, 1000.0):
        hd.make(
            f"edd_poisson{int(pk)}",
            sweep,
            2.0,
            0.0,
            note + f"ポアソン（ピーク {int(pk)}）。",
            poisson=pk,
        )
    for L in MOTION:
        out = DATA / f"edd_motion{L}"
        if (out / "README.txt").exists():
            continue
        (out / "gt").mkdir(parents=True, exist_ok=True)
        (out / "blurry").mkdir(parents=True, exist_ok=True)
        thetas = {}
        for p in sweep:
            gt = hd.gt_image(p)
            gt.save(out / "gt" / f"{p.stem}.png")
            theta = float(
                np.random.default_rng(zlib.crc32(f"hr256/motion{L}/{p.stem}".encode())).uniform(
                    0, math.pi
                )
            )
            thetas[p.stem] = theta
            x = torch.from_numpy(np.asarray(gt, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[
                None
            ]
            y = conv_rgb(x, torch.from_numpy(motion_kernel(L * SCALE, theta)).float())
            g = torch.Generator().manual_seed(
                zlib.crc32(f"hr256/motion{L}/{p.stem}/noise".encode())
            )
            y = y + torch.randn(y.shape, generator=g) * 0.02
            arr = ((y[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
            Image.fromarray(arr, mode="RGB").save(out / "blurry" / f"{p.stem}.png")
        (out / "thetas.json").write_text(json.dumps(thetas), "utf-8")
        (out / "README.txt").write_text(
            note
            + f"直線の動きボケ {L} × 2.56 画素、向きは画像ごとの乱数（thetas.json）、雑音 0.02。97 枚。\n",
            "utf-8",
        )
        print(f"  edd_motion{L}: {len(sweep)} 枚", flush=True)


def rl_rgb(x0: torch.Tensor, y: torch.Tensor, k: torch.Tensor, n: int) -> torch.Tensor:
    kf = torch.flip(k, dims=(-2, -1))
    xk = torch.clamp((x0 + 1) / 2, min=EPS)
    y01 = torch.clamp((y + 1) / 2, min=EPS)
    for _ in range(n):
        xk = xk * conv_rgb(y01 / torch.clamp(conv_rgb(xk, k), min=EPS), kf)
    return xk * 2 - 1


@torch.no_grad()
def restore(
    model, d, y, t_hat: int, lam: float, alpha: float, kernel: torch.Tensor | None
) -> torch.Tensor:
    """5 ステップの逆過程。alpha > 0 なら最後以外のステップで RL-DC（kernel が None なら推定した時刻の等方ガウシアン）。"""
    steps = d.step_schedule(d.num_timesteps, 5, t_hat)
    x = y
    for k, t_idx in enumerate(steps):
        last = k == len(steps) - 1
        t = torch.full((1,), t_idx, dtype=torch.long, device=y.device)
        x0 = model(x, t)
        s = torch.clamp(torch.quantile(x0.abs().view(1, -1), 0.99), min=1.0)
        x0 = torch.clamp(x0, -s, s) / s
        if not last and alpha > 0:
            kk = (
                kernel
                if kernel is not None
                else torch.from_numpy(gauss_kernel(float(d.sigmas[t_hat]))).float().to(y.device)
            )
            x0 = (1 - alpha) * x0 + alpha * rl_rgb(x0, y, kk, N_RL)
        if last:
            return x0
        x = d.blur(x0, torch.full_like(t, steps[k + 1])) + lam * (x - d.blur(x0, t))
    return x


def runner(n024: bool):
    he = _load("he", "2026-11-29_hires_eval.py")
    he.DATA, he.BORDER = DATA, 20
    if n024:
        he.RUNS["estimator"] = "estimator_color_hr256_n024"
        he.RUNS["tcnaf_indep"] = "cold_nafnet_color_hr256_n024"
    from deblur.diffusion import BlurringDiffusion

    dev = "cuda"
    est, _ = he.load("estimator", dev)
    pred, _ = he.load("tcnaf_indep", dev)
    d = BlurringDiffusion(0.02 * he.SCALE, 2.0 * he.SCALE, 50, device=dev)
    restore.he = he
    return he, est, pred, d


def estimate(he, est, y) -> tuple[int, float]:
    from deblur.models.estimator import NOISE_SCALE

    out = est(y)
    return int((out[0, 0].clamp(0, 1) * 49).round()), float(out[0, 1].clamp(min=0) * NOISE_SCALE)


def lam_of(n: float, tau: float) -> float:
    return min(1.0, (tau / max(n, 1e-8)) ** 0.25)


@torch.no_grad()
def part_lam(smoke: bool, n024: bool = True) -> dict:
    he, est, pred, d = runner(n024)
    sc = he.Scorer("cuda")
    taus = (0.01, 0.02, 0.05, 0.1, 0.2, 1.0)
    res: dict = {}
    for s in (
        "val_eqnoise0.02",
        "val_eqnoise0.02_sigma1.0",
        "edd_eqnoise0.02",
        "edd_eqnoise0.05",
        "edd_eqnoise0.1",
    ):
        acc: dict = {}
        for p in sorted((DATA / s / "blurry").glob("*.png"))[: 2 if smoke else None]:
            y = he.load_rgb(p, "cuda")
            gt = np.asarray(Image.open(DATA / s / "gt" / p.name).convert("RGB"))
            t_hat, n = estimate(he, est, y)
            acc.setdefault("input", []).append(sc(gt, he.to_u8(y)))
            for tau in taus:
                acc.setdefault(f"tau{tau}", []).append(
                    sc(gt, he.to_u8(restore(pred, d, y, t_hat, lam_of(n, tau), 0.0, None)))
                )
            acc.setdefault("noise_hat", []).append([n, 0, 0])
        res[s] = {k: np.mean(v, axis=0).tolist() for k, v in acc.items()}
        print(f"  {s} 完了", flush=True)
    val = np.mean(
        [
            [res[s][f"tau{t}"] for t in taus]
            for s in ("val_eqnoise0.02", "val_eqnoise0.02_sigma1.0")
        ],
        axis=0,
    )
    best = max(v[0] for v in val)
    res["selected_tau"] = min(
        (t for t, v in zip(taus, val, strict=True) if v[0] >= best - 0.1),
        key=lambda t: val[taus.index(t)][2],
    )
    return res


@torch.no_grad()
def part_rl(smoke: bool) -> dict:
    he, est, pred, d = runner(False)
    sc = he.Scorer("cuda")
    sets = (
        [f"edd_sigma{s}" for s in (4.5, 5.0, 6.0, 7.0)]
        + [f"edd_noise{n}" for n in (0.1, 0.15)]
        + ["edd_poisson300", "edd_poisson1000"]
        + [f"edd_motion{L}" for L in MOTION]
    )
    if os.environ.get("RL_SETS"):  # 一部の集合だけ流す（結果は rl.json に足す）
        sets = os.environ["RL_SETS"].split(",")
    res: dict = {}
    for s in sets:
        acc: dict = {}
        thetas = json.loads((DATA / s / "thetas.json").read_text()) if "motion" in s else {}
        for p in sorted((DATA / s / "blurry").glob("*.png"))[: 2 if smoke else None]:
            y = he.load_rgb(p, "cuda")
            gt = np.asarray(Image.open(DATA / s / "gt" / p.name).convert("RGB"))
            t_hat, n = estimate(he, est, y)
            lam = lam_of(n, 0.03)
            true_k = None
            if "sigma" in s:
                true_k = (
                    torch.from_numpy(gauss_kernel(float(re.findall(r"[\d.]+", s)[0]) * SCALE))
                    .float()
                    .cuda()
                )
            elif "motion" in s:
                L = int(re.findall(r"\d+", s)[0])
                true_k = torch.from_numpy(motion_kernel(L * SCALE, thetas[p.stem])).float().cuda()
            acc.setdefault("input", []).append(sc(gt, he.to_u8(y)))
            acc.setdefault("RL-DC なし", []).append(
                sc(gt, he.to_u8(restore(pred, d, y, t_hat, lam, 0.0, None)))
            )
            for a in (0.1, 0.5):
                acc.setdefault(f"推定ガウシアン α={a}", []).append(
                    sc(gt, he.to_u8(restore(pred, d, y, t_hat, lam, a, None)))
                )
                if true_k is not None:
                    acc.setdefault(f"真の PSF α={a}", []).append(
                        sc(gt, he.to_u8(restore(pred, d, y, t_hat, lam, a, true_k)))
                    )
            acc.setdefault("sigma_hat", []).append(
                [float(d.sigmas[t_hat]) / SCALE, n, 0]
            )  # 100×100 換算（2026-12-02 修正: 以前は 5.12 で割っていた）
        res[s] = {k: np.mean(v, axis=0).tolist() for k, v in acc.items()}
        print(f"  {s} 完了", flush=True)
    return res


def report(part: str, res: dict) -> str:
    L = [f"## {part}（2026-12-02）", ""]
    if part in ("lam", "lam_std"):
        L += [
            f"検証用で選んだ τ = {res['selected_tau']}（PSNR が最良から 0.1 dB 以内で LPIPS 最小）。PSNR / LPIPS。τ = 1.0 は λ = 1（元の Cold Diffusion）。",
            "",
        ]
        keys = [k for k in res["edd_eqnoise0.02"] if k not in ("noise_hat",)]
        L += [
            "| 集合 | 推定した雑音 | " + " | ".join(keys) + " |",
            "|---|---|" + "---|" * len(keys),
        ]
        for s, v in res.items():
            if s == "selected_tau":
                continue
            L.append(
                f"| {s} | {v['noise_hat'][0]:.3f} | "
                + " | ".join(f"{v[k][0]:.2f} / {v[k][2]:.4f}" for k in keys)
                + " |"
            )
    else:
        keys = [
            "input",
            "RL-DC なし",
            "推定ガウシアン α=0.1",
            "推定ガウシアン α=0.5",
            "真の PSF α=0.1",
            "真の PSF α=0.5",
        ]
        L += [
            "PSNR / LPIPS。RL-DC なしは 256 で選んだ τ = 0.03。σ̂ は 100×100 換算。",
            "",
            "| 集合 | σ̂ | " + " | ".join(keys) + " |",
            "|---|---|" + "---|" * len(keys),
        ]
        for s, v in res.items():
            L.append(
                f"| {s} | {v['sigma_hat'][0]:.2f} | "
                + " | ".join(f"{v[k][0]:.2f} / {v[k][2]:.4f}" if k in v else "–" for k in keys)
                + " |"
            )
    text = "\n".join(L) + "\n\n"
    old = (
        REPORT.read_text("utf-8")
        if REPORT.exists()
        else "# 256×256 のカラーで λ と RL-DC が効く条件（2026-12-02、§97）\n\n"
    )
    old = re.sub(rf"## {part}（2026-12-02）\n.*?(?=\n## |\Z)", "", old, flags=re.S)
    REPORT.write_text(old.rstrip() + "\n\n" + text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("data", "lam", "lam_std", "rl"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.part == "data":
        data()
        return
    assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
    res = {
        "lam": part_lam,
        "lam_std": lambda s: part_lam(s, n024=False),
        "rl": part_rl,
    }[a.part](a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    prev = OUT / f"{a.part}{'_smoke' if a.smoke else ''}.json"
    if a.part == "rl" and os.environ.get("RL_SETS") and prev.exists():
        res = {**json.loads(prev.read_text("utf-8")), **res}
    (OUT / f"{a.part}{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    if not a.smoke:
        print(report(a.part, res))


if __name__ == "__main__":
    main()
