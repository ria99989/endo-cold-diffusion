"""RL-DC の効果が見える復元例の図と、RL-DC が足した成分の帯域ごとの相関（2026-11-02、研究メモ §43）。

背景: 本文 3.5 節は「強いボケでは、ネットワークの出力で弱まったコントラストを RL-DC が戻す」と説明している。
主なテスト集合（雑音 0.02）では最終版の RL-DC の変化は小さく（平均 0.2 階調）目では見えないが、
雑音 0.05 の集合では LPIPS が平均 0.02 下がり、粘膜の濃淡が見て分かる。
  1. 図: 雑音 0.05 の集合で、RL-DC による LPIPS の改善（2 つの予測ネットワークの小さい方）が大きい 2 枚の
     正解・入力・RL-DC なし・ありを、全体と拡大で並べる。
  2. 数値: RL-DC が足した成分（あり − なし）と、RL-DC なしの出力に足りない成分（正解 − なし）の相関を、
     3 つの帯域（ガウシアンの差: 標準偏差 3 と 8・1 と 3・0.5 と 1 画素）ごとに画像で平均する。
     正なら正解に近づく方向に足している。
復元画像は experiments/2026-10-17_hallucination_ablation.py が保存したもの（学習し直した重み、研究メモ §37）:
  RL-DC なし = <予測>_cold_lam（適応 λ、RL-DC なし）、あり = <予測>（最終版）。違いは RL-DC だけ。

実行: python experiments/2026-11-02_rldc_examples.py
出力: figures/journal/rldc_examples.{pdf,png,tif}、results/rldc_examples/result.json、
      results/rldc_examples_2026-11-02.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.evaluate import load_gray  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr  # noqa: E402

OUT = ROOT / "runs/20261018_hallucination_outputs_trainsplit"
GT_DIR = ROOT / "data/EDD2020/originalImages"
SETS = {  # 出力のフォルダ → (入力のフォルダ, 雑音の標準偏差)
    "EDD2020_386_枚": (ROOT / "derived/edd_sigma2.0_noise0.02", 0.02),
    "雑音_0.05": (ROOT / "derived/edd_sigma2.0_noise0.05", 0.05),
}
FIG_SET = "雑音_0.05"
PRED = {"unet_v2": "TransUNet", "tcnaf_indep": "NAFNet"}
BANDS = {
    "coarse": (3.0, 8.0),
    "mid": (1.0, 3.0),
    "fine": (0.5, 1.0),
}  # ガウシアンの差の標準偏差（画素）
C = slice(8, -8)  # 指標は端 8 画素を除く（図 2 と同じ）
CROP = 32
# 拡大する領域（左上の行, 列）。図 2 の規則（正解の高周波が最大）は端のテキストや反射に寄るので、
# ひだと粘膜が写る領域を画像を見て決めた
CROPS = {"EDD2020_B0011": (56, 40), "EDD2020_B0031": (56, 52)}
N_EXAMPLES = 2


def load(set_dir: str, stem: str, key: str) -> np.ndarray:
    if key == "gt":
        return load_gray(GT_DIR / f"{stem}.jpg", (100, 100)).astype(np.float64)
    if key == "input":
        p = next(SETS[set_dir][0].glob(f"{stem}.*"))
        return np.asarray(Image.open(p).convert("L").resize((100, 100)), dtype=np.float64)
    return np.asarray(Image.open(OUT / set_dir / key / f"{stem}.png"), dtype=np.float64)


def band(x: np.ndarray, s1: float, s2: float) -> np.ndarray:
    return gaussian_filter(x, s1) - gaussian_filter(x, s2)


def analyze(lp: LPIPSMetric) -> dict:
    res: dict = {}
    for sd in SETS:
        stems = sorted(p.stem for p in (OUT / sd / "unet_v2").glob("*.png"))
        per: dict = {}
        for s in stems:
            gt = load(sd, s, "gt")
            g8 = gt.astype(np.uint8)[C, C]
            per[s] = {}
            for k in PRED:
                on, off = load(sd, s, k), load(sd, s, f"{k}_cold_lam")
                rec = {
                    "off": [
                        float(psnr(g8, off.astype(np.uint8)[C, C])),
                        lp(g8, off.astype(np.uint8)[C, C]),
                    ],
                    "on": [
                        float(psnr(g8, on.astype(np.uint8)[C, C])),
                        lp(g8, on.astype(np.uint8)[C, C]),
                    ],
                    "mean_abs_diff": float(np.abs(on - off).mean()),
                }
                for b, (s1, s2) in BANDS.items():
                    a = band(on - off, s1, s2)[C, C].ravel()
                    m = band(gt - off, s1, s2)[C, C].ravel()
                    rec[f"corr_{b}"] = float(np.corrcoef(a, m)[0, 1]) if a.std() > 1e-9 else None
                per[s][k] = rec
        summ = {}
        for k in PRED:
            rs = [per[s][k] for s in stems]
            summ[k] = {
                "n": len(rs),
                "mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in rs])),
                "dPSNR": float(np.mean([r["on"][0] - r["off"][0] for r in rs])),
                "dLPIPS": float(np.mean([r["on"][1] - r["off"][1] for r in rs])),
                **{
                    f"corr_{b}": float(
                        np.mean([r[f"corr_{b}"] for r in rs if r[f"corr_{b}"] is not None])
                    )
                    for b in BANDS
                },
                "n_corr": int(sum(r["corr_mid"] is not None for r in rs)),
            }
        res[sd] = {"summary": summ, "per_image": per}
    return res


def pick(res: dict) -> list[str]:
    """雑音 0.05 の集合で、RL-DC による LPIPS の改善（2 つの予測の小さい方）が大きい順。"""
    per = res[FIG_SET]["per_image"]
    gain = {s: min(d[k]["off"][1] - d[k]["on"][1] for k in PRED) for s, d in per.items()}
    return sorted(gain, key=gain.get, reverse=True)[:N_EXAMPLES]


def figure(res: dict, stems: list[str]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from deblur.plotting import JOURNAL_FIG_WIDTH, apply_paper_style, save_figure

    apply_paper_style("journal")
    cols = [("gt", "Ground truth", None), ("input", "Blurry input\n($\\sigma_n = 0.05$)", None)]
    for k, name in PRED.items():
        cols += [
            (f"{k}_cold_lam", f"{name}\nwithout RL-DC", (k, "off")),
            (k, f"{name}\nwith RL-DC", (k, "on")),
        ]
    ncol, nrow = len(cols), 2 * len(stems)
    w = JOURNAL_FIG_WIDTH["double"]
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(w, w / ncol * nrow * 1.02 + 0.35), layout="constrained"
    )
    per = res[FIG_SET]["per_image"]
    for r, s in enumerate(stems):
        i0, j0 = CROPS[s]
        for c, (key, title, met) in enumerate(cols):
            x = load(FIG_SET, s, key)
            a_full, a_zoom = axes[2 * r, c], axes[2 * r + 1, c]
            kw = {"cmap": "gray", "vmin": 0, "vmax": 255, "interpolation": "nearest"}
            a_full.imshow(x, **kw)
            a_full.add_patch(
                Rectangle((j0 - 0.5, i0 - 0.5), CROP, CROP, fill=False, ec="#FFD400", lw=0.6)
            )
            a_zoom.imshow(x[i0 : i0 + CROP, j0 : j0 + CROP], **kw)
            for a in (a_full, a_zoom):
                a.set_xticks([])
                a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_linewidth(0.4)
            if met is not None:
                p, lv = per[s][met[0]][met[1]]
                a_zoom.set_xlabel(f"{p:.2f} / {lv:.3f}", fontsize=8, labelpad=1.5)
            if r == 0:
                a_full.set_title(title, fontsize=8, pad=2)
        # 部分図のラベルは図 4・5・7 と同じ太字の小文字（投稿規定: lowercase letters、2026-11-07 に「(a)」から変更）
        axes[2 * r, 0].set_ylabel(rf"$\mathbf{{{chr(97 + r)}}}$  full", fontsize=8)
        axes[2 * r + 1, 0].set_ylabel("zoom", fontsize=8)
    for f in save_figure(fig, ROOT / "figures/journal/rldc_examples", artwork="combination"):
        print("✅", f)
    plt.close(fig)


def report(res: dict, stems: list[str]) -> str:
    lines = [
        "# RL-DC の効果が見える例と、足した成分の帯域ごとの相関（2026-11-02、研究メモ §43）",
        "",
        "スクリプト: experiments/2026-11-02_rldc_examples.py。学習し直した重み（§37）。"
        " RL-DC なし = `<予測>_cold_lam`、あり = 最終版。指標は端 8 画素を除く。",
        "相関: RL-DC が足した成分（あり − なし）と、なしの出力に足りない成分（正解 − なし）の相関係数の画像平均。"
        " 帯域はガウシアンの差（coarse: 3 と 8 px、mid: 1 と 3 px、fine: 0.5 と 1 px）。",
        "",
        "| 集合 | 予測 | 枚数 | 平均の差（階調） | ΔPSNR [dB] | ΔLPIPS | 相関 coarse | 相関 mid | 相関 fine |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sd, v in res.items():
        for k, s in v["summary"].items():
            lines.append(
                f"| {sd} | {PRED[k]} | {s['n']}（相関 {s['n_corr']}） | {s['mean_abs_diff']:.2f} | {s['dPSNR']:+.3f} | "
                f"{s['dLPIPS']:+.4f} | {s['corr_coarse']:+.3f} | {s['corr_mid']:+.3f} | {s['corr_fine']:+.3f} |"
            )
    lines += ["", f"## 図の画像（{FIG_SET}、LPIPS の改善が大きい順）", ""]
    lines += ["| 画像 | 予測 | なし PSNR / LPIPS | あり PSNR / LPIPS |", "|---|---|---|---|"]
    for s in stems:
        for k in PRED:
            d = res[FIG_SET]["per_image"][s][k]
            lines.append(
                f"| {s} | {PRED[k]} | {d['off'][0]:.2f} / {d['off'][1]:.3f} | {d['on'][0]:.2f} / {d['on'][1]:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    lp = LPIPSMetric("cuda")
    res = analyze(lp)
    stems = pick(res)
    print("図の画像:", stems)
    missing = [s for s in stems if s not in CROPS]
    if missing:
        raise SystemExit(f"拡大する領域が決まっていない画像: {missing}（CROPS に足す）")
    figure(res, stems)
    out = ROOT / "results/rldc_examples"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(
        json.dumps({"examples": stems, **res}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    md = ROOT / "results/rldc_examples_2026-11-02.md"
    md.write_text(report(res, stems), encoding="utf-8")
    print("✅", out / "result.json")
    print("✅", md)


if __name__ == "__main__":
    main()
