"""図 2: 復元画像の例（全体と拡大、DDPM のシードによる違い）（2026-10-17）。

ユーザーの懸念「手法の間で復元に差が無いと言われる」への対策を全て入れる:
  1. 画像は規則で選ぶ: 提案（時刻条件付き NAFNet）の PSNR が EDD2020 386 枚の 25・50・75 パーセンタイルの画像（本文）、
     10・40・60・90 パーセンタイルの画像（補足資料）。選り好みはしない。
  2. 拡大: 正解の高周波のエネルギー（正解 − σ=2 のボケ）が最大の 32×32 の領域を自動で選び、全体の画像に枠を描いて拡大を並べる。
  3. 条件付き DDPM 50 ステップはシード 0 と 1 を並べ、2 枚の差 |x₀ − x₁| も示す（提案手法と直接回帰は決定的なので 0）。
  4. 各パネルにその画像の PSNR / LPIPS を書く。
画像は experiments/2026-10-17_hallucination_map.py が保存した復元画像（runs/20261017_hallucination_outputs/EDD2020_386_枚/）を使う。

実行: python experiments/2026-10-17_fig_examples.py
出力: figures/journal/restoration_examples.{pdf,png,tif}（図 2）、figures/journal/supp_restoration_examples.{pdf,png,tif}、
      results/fig_examples/selection.json（選んだ画像と各パネルの数値）
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.evaluate import load_gray  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr  # noqa: E402

GT_DIR = ROOT / "data/EDD2020/originalImages"
IN_DIR = ROOT / "derived/edd_sigma2.0_noise0.02"  # 2026-10-18 から reflect の集合（研究メモ §36）
# 学習し直した重み（DEBLUR_TRAIN_SPLIT=1、研究メモ §37）の復元画像は hallucination_map と同じく別のフォルダ
_HAL = (
    "runs/20261018_hallucination_outputs_trainsplit"
    if os.environ.get("DEBLUR_TRAIN_SPLIT", "0") == "1"
    else "runs/20261017_hallucination_outputs"
)
OUT_DIR = ROOT / _HAL / "EDD2020_386_枚"
SEL = ROOT / "results/fig_examples/selection.json"
CROP = 32
BORDER = 8
COLS = [
    ("gt", "Ground truth"),
    ("input", "Blurry input"),
    ("nafnet", "NAFNet"),
    ("restormer", "Restormer"),
    ("ddpm50", "DDPM (50)\nseed 0"),
    ("ddpm50_seed1", "DDPM (50)\nseed 1"),
    ("seed_diff", "|seed 0 −\nseed 1|"),
    ("unet_v2", "Proposed\n(TransUNet)"),
    ("tcnaf_indep", "Proposed\n(NAFNet)"),
]
DIFF_MAX = 64  # 差の表示の上限（0〜255 の尺度）


def input_path(stem: str) -> Path:
    return next(p for p in IN_DIR.iterdir() if p.stem == stem)


def load(stem: str, key: str) -> np.ndarray:
    if key == "gt":
        return load_gray(GT_DIR / f"{stem}.jpg", (100, 100)).astype(np.float64)
    if key == "input":
        img = Image.open(input_path(stem)).convert("L").resize((100, 100), Image.BILINEAR)
        return np.asarray(img, dtype=np.float64)
    return np.asarray(Image.open(OUT_DIR / key / f"{stem}.png"), dtype=np.float64)


C = slice(8, -8)  # PSNR・LPIPS は端 8 画素を除いて計算する（研究メモ §35）


def crop_box(gt: np.ndarray) -> tuple[int, int]:
    """正解の高周波のエネルギーが最大の CROP×CROP の左上（端 BORDER 画素は除く）。"""
    hf = (gt - gaussian_filter(gt, 2.0)) ** 2
    best, pos = -1.0, (BORDER, BORDER)
    for i in range(BORDER, 100 - BORDER - CROP + 1, 2):
        for j in range(BORDER, 100 - BORDER - CROP + 1, 2):
            e = hf[i : i + CROP, j : j + CROP].sum()
            if e > best:
                best, pos = e, (i, j)
    return pos


def select() -> dict:
    """提案（時刻条件付き NAFNet）の PSNR のパーセンタイルで画像を選ぶ。"""
    stems = sorted(p.stem for p in (OUT_DIR / "tcnaf_indep").glob("*.png"))
    vals = np.array([psnr(load(s, "gt")[C, C], load(s, "tcnaf_indep")[C, C]) for s in stems])
    order = np.argsort(vals)

    def at(q: int) -> str:
        return stems[order[int(round(q / 100 * (len(stems) - 1)))]]

    return {
        "main": {q: at(q) for q in (75, 50, 25)},
        "supp": {q: at(q) for q in (90, 60, 40, 10)},
        "n": len(stems),
    }


def figure(examples: dict[int, str], name: str, lp: LPIPSMetric) -> dict:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from deblur.plotting import JOURNAL_FIG_WIDTH, apply_paper_style, save_figure

    apply_paper_style("journal")  # 文字は投稿規定の下限 8 pt（2026-10-23 に 6.5〜7 pt から上げた）
    ncol, nrow = len(COLS), 2 * len(examples)
    w = JOURNAL_FIG_WIDTH["double"]
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(w, w / ncol * nrow * 1.07 + 0.3), layout="constrained"
    )
    record = {}
    for r, (q, stem) in enumerate(examples.items()):
        gt = load(stem, "gt")
        imgs = {k: load(stem, k) for k, _ in COLS if k not in ("gt", "seed_diff")}
        imgs["gt"] = gt
        imgs["seed_diff"] = np.abs(imgs["ddpm50"] - imgs["ddpm50_seed1"])
        i0, j0 = crop_box(gt)
        rec = {"stem": stem, "percentile": q, "crop": [i0, j0]}
        for c, (k, title) in enumerate(COLS):
            a_full, a_zoom = axes[2 * r, c], axes[2 * r + 1, c]
            x = imgs[k]
            if k == "seed_diff":
                kw = {"cmap": "magma", "vmin": 0, "vmax": DIFF_MAX}
                label = f"RMS {np.sqrt(np.mean(x**2)):.1f}"
                rec[k] = float(np.sqrt(np.mean(x**2)))
            else:
                kw = {"cmap": "gray", "vmin": 0, "vmax": 255}
                if k == "gt":
                    label = ""
                else:
                    u8 = np.clip(np.round(x), 0, 255).astype(np.uint8)
                    g8 = gt.astype(np.uint8)[C, C]
                    p, lv = psnr(g8, u8[C, C]), lp(g8, u8[C, C])
                    label = f"{p:.2f} / {lv:.3f}"
                    rec[k] = [float(p), float(lv)]
            a_full.imshow(x, interpolation="nearest", **kw)
            a_full.add_patch(
                Rectangle((j0 - 0.5, i0 - 0.5), CROP, CROP, fill=False, ec="#FFD400", lw=0.6)
            )
            a_zoom.imshow(x[i0 : i0 + CROP, j0 : j0 + CROP], interpolation="nearest", **kw)
            for a in (a_full, a_zoom):
                a.set_xticks([])
                a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_linewidth(0.4)
            if label:
                a_zoom.set_xlabel(label, fontsize=8, labelpad=1.5)
            if r == 0:
                a_full.set_title(title, fontsize=8, pad=2)
        # 部分図のラベルは図 4・5・7 と同じ太字の小文字（投稿規定: lowercase letters、2026-11-07 に「(a)」から変更）
        axes[2 * r, 0].set_ylabel(rf"$\mathbf{{{chr(97 + r)}}}$  full", fontsize=8)
        axes[2 * r + 1, 0].set_ylabel("zoom", fontsize=8)
        record[str(q)] = rec
    for f in save_figure(fig, ROOT / f"figures/journal/{name}", artwork="combination"):
        print("✅", f)
    plt.close(fig)
    return record


def main() -> None:
    sel = select()
    lp = LPIPSMetric("cpu")
    out = {"selection": sel}
    out["main"] = figure(sel["main"], "restoration_examples", lp)
    out["supp"] = figure(sel["supp"], "supp_restoration_examples", lp)
    SEL.parent.mkdir(parents=True, exist_ok=True)
    SEL.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("✅", SEL)


if __name__ == "__main__":
    main()
