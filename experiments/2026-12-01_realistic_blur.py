"""実際の焦点ずれに近い、学習していないボケでの評価（査読者 3 の M6 に関連、2026-12-01、研究メモ §94、ユーザーの依頼）。

実際の動画のフレームは評価に使えなかった（§90）ので、実際の焦点ずれの 2 つの特徴を合成で模擬する。
  円板    ボケの形が円板（レンズの焦点ずれの幾何光学の PSF）。半径 R = 2σ（1 軸あたりの分散 R²/4 がガウシアンの σ² と同じ）で、
          σ = 1.0・1.5・2.0 に対応する R = 2・3・4 画素。比べるため、同じ画像・同じ雑音で、同じ σ のガウシアンも作る。
  場所で変わる  画像の上から下へ σ が 0.5 → 2.0 と直線的に変わるガウシアン（奥行きの変化の模擬）。σ を 0.25 刻みの 7 段階でぼかし、
          行ごとに、その行の σ を挟む 2 段階の結果を線形に混ぜる。
テスト画像: EDD2020 の 97 枚（splits/edd_sweep.txt）、100×100 のグレー（正解は load_gray、表 2a と同じ）、雑音 0.02（量子化は保存で入る）。
ぼかしは reflect の境界（deblur のカーネルと同じ）。乱数は画像名から決める。
評価: 表 2a と同じ重み・同じ手順（jt.Runner.run）で、入力・NAFNet・Restormer・条件付き DDPM 50・提案手法 2 つ。中央 84×84 の PSNR / LPIPS。
      加えて、提案手法の出力を推定した時刻でぼかし直した画像と観測の差の標準偏差 / 真の雑音（量子化を含む）。1 を大きく超えると、
      予測が観測を説明しきれていない（M6 の、推定のずれによる信号に依存する項が効いている）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_realistic_blur.py [--smoke]
出力: derived/realistic_blur/<集合>/*.png、results/realistic_blur/result{,_smoke}.json、results/realistic_blur_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc = jt.tc

DATA = ROOT / "derived/realistic_blur"
OUT = ROOT / "results/realistic_blur"
REPORT = ROOT / "results/realistic_blur_2026-12-01.md"
NOISE = 0.02
K = 101
KEYS = ("input", "nafnet", "restormer", "ddpm50", "unet_v2", "tcnaf_indep")
NAMES = {
    "input": "入力",
    "nafnet": "NAFNet",
    "restormer": "Restormer",
    "ddpm50": "DDPM 50",
    "unet_v2": "提案（TransUNet）",
    "tcnaf_indep": "提案（NAFNet）",
}


def kernel(kind: str, s: float) -> torch.Tensor:
    r = torch.arange(K, dtype=torch.float64) - K // 2
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    if kind == "gauss":
        k = torch.exp(-(xx**2 + yy**2) / (2 * s**2))
    else:  # 円板（半径 R = 2σ）。縁は 4 倍の細かさで面積を数えてなめらかにする
        R = 2 * s
        sub = (torch.arange(4, dtype=torch.float64) + 0.5) / 4 - 0.5
        k = torch.zeros(K, K, dtype=torch.float64)
        for dy in sub:
            for dx in sub:
                k += ((xx + dx) ** 2 + (yy + dy) ** 2 <= R**2).double()
    return (k / k.sum()).float()[None, None]


def blur(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    p = K // 2
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k)


def varying(x: torch.Tensor) -> torch.Tensor:
    levels = [0.5 + 0.25 * i for i in range(7)]
    stack = torch.stack([blur(x, kernel("gauss", s)) for s in levels])  # (7, 1, 1, H, W)
    h = x.shape[-2]
    sig = torch.linspace(0.5, 2.0, h)
    idx = ((sig - 0.5) / 0.25).clamp(0, 5.999)
    lo, w = idx.floor().long(), (idx - idx.floor())
    out = torch.empty_like(x)
    for i in range(h):
        out[..., i, :] = (1 - w[i]) * stack[lo[i], ..., i, :] + w[i] * stack[lo[i] + 1, ..., i, :]
    return out


SETS = {
    **{f"ガウシアン σ={s}": ("gauss", s) for s in (1.0, 1.5, 2.0)},
    **{f"円板 R={2 * s:g}（σ={s} 相当）": ("disk", s) for s in (1.0, 1.5, 2.0)},
    "場所で変わる σ=0.5→2.0": ("vary", 0.0),
}


def set_dir(name: str) -> Path:
    return DATA / name.split("（")[0].replace(" ", "_").replace("→", "-")


def make() -> None:
    stems = [
        Path(s.strip()).stem
        for s in (ROOT / "splits/edd_sweep.txt").read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]
    paths = [tc.EDD_GT / f"{s}.jpg" for s in stems]
    for name, (kind, s) in SETS.items():
        d = set_dir(name)
        if d.exists() and len(list(d.glob("*.png"))) == len(paths):
            continue
        d.mkdir(parents=True, exist_ok=True)
        for p in paths:
            g = torch.from_numpy(load_gray(p, (100, 100)).astype(np.float32) / 127.5 - 1)[
                None, None
            ]
            y = varying(g) if kind == "vary" else blur(g, kernel(kind, s))
            gen = torch.Generator().manual_seed(zlib.crc32(f"realistic/{name}/{p.stem}".encode()))
            y = y + torch.randn(y.shape, generator=gen) * NOISE
            arr = ((y[0, 0].clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
            Image.fromarray(arr, mode="L").save(d / f"{p.stem}.png")
        print(f"  {name}: {len(paths)} 枚", flush=True)


@torch.no_grad()
def evaluate(smoke: bool) -> dict:
    run = jt.Runner("cuda")
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    s_true = math.sqrt(NOISE**2 + QUANTIZATION_STD**2)
    res = {}
    for name in SETS:
        sc.acc.clear()
        ratios, sig_hat = {k: [] for k in ("unet_v2", "tcnaf_indep")}, []
        paths = sorted(set_dir(name).glob("*.png"))[: 3 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to("cuda")
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            out = run.run(y, None, None)
            t_hat, _ = run.r.est.estimate(y, tc.T)
            t = torch.full((1,), int(t_hat[0]), dtype=torch.long, device="cuda")
            sig_hat.append(float(run.r.d.sigmas[int(t_hat[0])]))
            for k in KEYS:
                sc.add(k, gt[c, c], out[k][c, c])
            for k in ratios:
                x = torch.from_numpy(out[k].astype(np.float32) / 127.5 - 1)[None, None].to("cuda")
                r = run.r.d.blur(x, t) - y
                ratios[k].append(float(r[..., c, c].std()) / s_true)
        res[name] = {
            "means": sc.means(),
            "ratio": {k: float(np.median(v)) for k, v in ratios.items()},
            "sigma_hat": float(np.mean(sig_hat)),
            "n": len(paths),
        }
        print(f"  {name} 完了", flush=True)
    return res


def report(res: dict, smoke: bool) -> str:
    L = [
        "# 実際の焦点ずれに近い、学習していないボケでの評価（2026-12-01、§94）",
        "",
        "EDD2020 の 97 枚、100×100 のグレー、雑音 0.02。PSNR [dB] / LPIPS（中央 84×84）。",
        "残差の比 = 提案手法の出力をぼかし直した画像と観測の差の標準偏差 / 真の雑音（中央値。約 1 なら予測が観測を説明できている）。",
        "",
        "| 集合 | σ̂ の平均 | " + " | ".join(NAMES.values()) + " | 残差の比（TransUNet / NAFNet） |",
        "|---|---|" + "---|" * len(NAMES) + "---|",
    ]
    for name, r in res.items():
        best = min(r["means"][k][2] for k in KEYS if k != "input")
        cells = []
        for k in KEYS:
            v = r["means"][k]
            lp = f"**{v[2]:.4f}**" if v[2] == best else f"{v[2]:.4f}"
            cells.append(f"{v[0]:.2f} / {lp}")
        L.append(
            f"| {name} | {r['sigma_hat']:.2f} | "
            + " | ".join(cells)
            + f" | {r['ratio']['unet_v2']:.2f} / {r['ratio']['tcnaf_indep']:.2f} |"
        )
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    make()
    res = evaluate(a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    print(report(res, a.smoke))


if __name__ == "__main__":
    main()
