"""TransUNet の構造の分析（configs/arch_*.yaml の短い学習）の評価（2026-10-08）。

構造の能力そのものを比べるため、真の時刻 t を与えた 1 回の予測 x̂0 の画質を、学習に使っていない val 100 枚
（splits/val_select.txt）で測る。劣化は t ∈ {6, 12, 24, 37, 49}（σ=0.26〜2.0）のボケ＋ノイズ 0.02（画像ごとに固定の乱数）を
8bit に量子化したもの。加えて σ=2.0 で 5 ステップの逆過程（真の t から、λ=1、RL-DC α=0 と 0.5）と、
1 回の予測にかかる時間（バッチ 1）を測る。

実行: python experiments/2026-10-08_unet_arch_eval.py [--names arch_u0_orig ...] [--report]
出力: results/unet_arch/<name>.json、results/unet_arch_2026-10-08.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.blur_estimate import predict_clipped  # noqa: E402
from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr, ssim  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

OUT = ROOT / "results/unet_arch"
REPORT = ROOT / "results/unet_arch_2026-10-08.md"
TS = [6, 12, 24, 37, 49]
NOISE = 0.02
NAMES = [
    "arch_u0_orig",
    "arch_u1_lowattn",
    "arch_u2_res",
    "arch_u3_skip",
    "arch_u4_ln",
    "arch_u5_film",
    "arch_u6_all",
    "arch_u7_all_wide",
    "arch_u8_all_big",
    "arch_n0_tcnafnet",
]
DESC = {
    "arch_u0_orig": "元の TransUNet（自己注意は全ての段）",
    "arch_u1_lowattn": "自己注意を 25×25 の段だけ",
    "arch_u2_res": "u1＋入力＋残差の出力",
    "arch_u3_skip": "u1＋縮小前の出力をスキップ結合",
    "arch_u4_ln": "u1＋LayerNorm",
    "arch_u5_film": "u1＋FiLM の時刻の条件付け",
    "arch_u6_all": "u1＋u2〜u5 の全て",
    "arch_u7_all_wide": "u6＋最後の段のチャネル 32",
    "arch_u8_all_big": "u6 のチャネル 1.5 倍",
    "arch_n0_tcnafnet": "参照: 時刻条件付き NAFNet",
}


def find_run(name: str) -> Path:
    runs = [
        p
        for p in sorted(ROOT.glob(f"runs/*_{name}"))
        if p.name.split("_", 1)[1] == name and (p / "checkpoints/last.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError(name)
    return runs[-1]


def degrade(d: BlurringDiffusion, x: torch.Tensor, t: int, seed_key: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(f"{seed_key}_{t}".encode()))
    y = d.blur(x, torch.tensor([t], device=x.device))
    y = y + (torch.randn(y.shape, generator=g) * NOISE).to(x.device)
    return torch.round((y.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1


def evaluate(name: str, dev: str) -> dict:
    run = find_run(name)
    cfg = load_config(run / "config.yaml")
    model = build_model(cfg.model.arch, 1, cfg.model.kwargs).to(dev).eval()
    model.load_state_dict(
        torch.load(run / "checkpoints/last.pt", map_location=dev, weights_only=True)
    )
    d = BlurringDiffusion(0.02, 2.0, 50, device=dev)
    lp = LPIPSMetric(dev)
    acc: dict[str, list[list[float]]] = {}

    def add(k, gt, x):
        a = acc.setdefault(k, [[], [], []])
        img = to_uint8(x[0])
        a[0].append(psnr(gt, img))
        a[1].append(ssim(gt, img))
        a[2].append(lp(gt, img))

    paths = read_file_list("data/train_images", ROOT / "splits/val_select.txt")
    with torch.no_grad():
        for p in paths:
            x = load_image(p, 100).unsqueeze(0).to(dev)
            gt = to_uint8(x[0])
            for t in TS:
                y = degrade(d, x, t, p.stem)
                add(f"x̂0 t={t}", gt, predict_clipped(model, y, t))
            y = degrade(d, x, 49, p.stem)
            for a in (0.0, 0.5):
                add(
                    f"5 ステップ α={a}",
                    gt,
                    d.restore(model, y, a, 10, num_steps=5, carry=1.0, start_t=49),
                )
        y = degrade(d, load_image(paths[0], 100).unsqueeze(0).to(dev), 49, "t")
        tt = torch.tensor([49], device=dev)
        ts = []
        for i in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(y, tt)
            torch.cuda.synchronize()
            if i >= 5:
                ts.append(time.perf_counter() - t0)
    log = (run / "train_log.csv").read_text().strip().splitlines()
    return {
        "name": name,
        "run": run.name,
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "train_seconds": sum(float(r.split(",")[2]) for r in log[1:]),
        "final_loss": float(log[-1].split(",")[1]),
        "forward_ms": float(np.mean(ts) * 1000),
        "metrics": {
            k: [float(np.mean(v[0])), float(np.mean(v[1])), float(np.mean(v[2]))]
            for k, v in acc.items()
        },
    }


def report() -> None:
    res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json")}
    names = [n for n in NAMES if n in res]
    keys = [f"x̂0 t={t}" for t in TS]
    L = [
        "# TransUNet の構造の分析（短い学習、2026-10-08）",
        "",
        "設定: `configs/arch_*.yaml`（構造以外は同一。splits/train.txt で 6 エポック、バッチ 8、AdamW 3e-4→余弦、L1、雑音 U(0,0.05)）。"
        "評価: `experiments/2026-10-08_unet_arch_eval.py`。val 100 枚（学習に不使用）、ノイズ 0.02、真の t を与えた 1 回の予測 x̂0。"
        "時間は学習と並行して測っているので目安。",
        "",
        "## 1. 1 回の予測 x̂0 の PSNR（dB）と構造の規模",
        "",
        "| 構造 | パラメータ | 1 回の予測 | 学習時間 | 最後の損失 | "
        + " | ".join(f"t={t}（σ={0.02 + 1.98 * t / 49:.2f}）" for t in TS)
        + " | 平均 |",
        "|---|---|---|---|---|" + "---|" * (len(TS) + 1),
    ]
    for n in names:
        r = res[n]
        ps = [r["metrics"][k][0] for k in keys]
        L.append(
            f"| {n.removeprefix('arch_')}: {DESC[n]} | {r['params_M']:.1f}M | {r['forward_ms']:.1f} ms "
            f"| {r['train_seconds'] / 60:.0f} 分 | {r['final_loss']:.4f} | "
            + " | ".join(f"{p:.2f}" for p in ps)
            + f" | **{np.mean(ps):.2f}** |"
        )
    L += [
        "",
        "## 2. LPIPS（1 回の予測 x̂0）と 5 ステップの逆過程（σ=2.0、真の t、λ=1）",
        "",
        "| 構造 | LPIPS 平均（x̂0） | 5 ステップ α=0（PSNR / SSIM / LPIPS） | 5 ステップ α=0.5 |",
        "|---|---|---|---|",
    ]
    for n in names:
        m = res[n]["metrics"]
        a0, a5 = m["5 ステップ α=0.0"], m["5 ステップ α=0.5"]
        L.append(
            f"| {n.removeprefix('arch_')} | {np.mean([m[k][2] for k in keys]):.4f} "
            f"| {a0[0]:.2f} / {a0[1]:.4f} / {a0[2]:.4f} | {a5[0]:.2f} / {a5[1]:.4f} / {a5[2]:.4f} |"
        )
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("✅", REPORT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not args.report:
        set_seed(42, True)
        torch.cuda.set_per_process_memory_fraction(0.3)
        OUT.mkdir(parents=True, exist_ok=True)
        for n in args.names or NAMES:
            if (OUT / f"{n}.json").exists():
                continue
            r = evaluate(n, "cuda")
            (OUT / f"{n}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
            print("✅", n, flush=True)
    report()


if __name__ == "__main__":
    main()
