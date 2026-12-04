"""RL-DC の効果を、PSNR・LPIPS 以外の指標で調べる（2026-11-28、ユーザーの依頼）。

§61（experiments/2026-11-27_rldc_ood.py）と同じ 15 条件・同じ画像・同じ方法で、RL-DC の狙い
（観測との整合を取り直し、ネットワークがなめらかにした構造のコントラストを戻す）に合う指標を測る。

方法（予測ネットワーク 2 つ。t̂・σ̂_n・λ は推定ネットワークから。RL-DC の有無だけが違う）:
  C  RL-DC なし（適応 λ）、D  RL-DC を全ての画像に、E  提案手法（σ̂_b ≥ s0 の画像だけ RL-DC）
指標（中央 84×84。画像は 8bit に丸めてから測る）:
  1. 周波数の帯域ごとの忠実性（§23・hallucination_compare と同じ定義、画像ごと）:
     中（0.10〜0.25 周期/画素）・高（0.25〜0.50）の帯域で、FRC（正解との相関）、
     相関する成分 PR·FRC²（正解に沿った細部、大きいほど良い）、無関係な成分 PR·(1 − FRC²)（描き足し・雑音、小さいほど良い）。
  2. エッジ: 正解と復元の Canny エッジ（σ=1.0）を 1 画素の許容で照合した適合率・再現率・F1。
  3. GMSD（勾配の大きさの類似度のばらつき、Xue et al. 2014。小さいほど良い）。
  4. LPIPS（VGG）: 主の LPIPS（AlexNet）と別の特徴で、見た目の差が同じ向きかを確かめる。
  5. 観測との整合: 推定した PSF でぼかし直した復元と観測の差の RMS を、推定した雑音の強さで割ったもの
     （1 に近いほど観測と雑音の範囲で合う。ボケの形が違う条件では PSF が誤りなので参考）。
E − C の画像ごとの差に Wilcoxon 符号順位検定（両側）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-28_rldc_metrics.py [--smoke] [--report]
出力: results/rldc_metrics/per_image{,_smoke}.json、results/rldc_metrics_2026-11-28{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from scipy.ndimage import binary_dilation, convolve
from scipy.stats import wilcoxon
from skimage.feature import canny

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み）"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ood = _load("rldc_ood", "2026-11-27_rldc_ood.py")
fa = _load("frequency_analysis", "2026-10-09_frequency_analysis.py")
jt, tc, ri, nf = ood.jt, ood.tc, ood.ri, ood.nf

OUT = ROOT / "results/rldc_metrics"
REPORT = ROOT / "results/rldc_metrics_2026-11-28.md"
B = jt.BORDER
BANDS = {"mid": (0.10, 0.25), "high": (0.25, 0.50)}
RING_F = np.arange(fa.N_RING) / fa.N
METHODS = ("C", "D", "E")
METRICS = {
    "frc_mid": ("FRC（中の帯域）", +1),
    "frc_high": ("FRC（高の帯域）", +1),
    "corr_mid": ("相関する成分（中）", +1),
    "corr_high": ("相関する成分（高）", +1),
    "unc_mid": ("無関係な成分（中）", -1),
    "unc_high": ("無関係な成分（高）", -1),
    "edge_p": ("エッジの適合率", +1),
    "edge_r": ("エッジの再現率", +1),
    "edge_f1": ("エッジの F1", +1),
    "gmsd": ("GMSD", -1),
    "lpips_vgg": ("LPIPS（VGG）", -1),
    "consist": ("観測との差 / 推定した雑音", 0),
}


def band_stats(img: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """画像 1 枚の帯域ごとの FRC・相関する成分・無関係な成分（100×100 全体の窓付きスペクトル）。"""
    fr, fg = fa.spectrum(img), fa.spectrum(gt)
    cross = fa.ring_sum((fr * np.conj(fg)).real)
    pr, pg = fa.ring_sum(np.abs(fr) ** 2), fa.ring_sum(np.abs(fg) ** 2)
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (RING_F >= lo) & (RING_F <= hi)
        frc = cross[m].sum() / math.sqrt(pr[m].sum() * pg[m].sum() + 1e-30)
        ratio = pr[m].sum() / (pg[m].sum() + 1e-30)
        out[f"frc_{b}"] = float(frc)
        out[f"corr_{b}"] = float(ratio * frc**2)
        out[f"unc_{b}"] = float(ratio * (1 - frc**2))
    return out


def edges(img: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    e, g = canny(img / 255.0, sigma=1.0), canny(gt / 255.0, sigma=1.0)
    st = np.ones((3, 3), bool)
    p = float((e & binary_dilation(g, st)).sum() / max(e.sum(), 1))
    r = float((g & binary_dilation(e, st)).sum() / max(g.sum(), 1))
    return {"edge_p": p, "edge_r": r, "edge_f1": 2 * p * r / (p + r + 1e-12)}


_PX = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], float) / 3


def gmsd(img: np.ndarray, gt: np.ndarray, c: float = 170.0) -> float:
    def gm(a: np.ndarray) -> np.ndarray:
        return np.hypot(convolve(a, _PX, mode="nearest"), convolve(a, _PX.T, mode="nearest"))

    g1, g2 = gm(gt.astype(float)), gm(img.astype(float))
    return float(((2 * g1 * g2 + c) / (g1**2 + g2**2 + c)).std())


class LpipsVgg:
    def __init__(self, dev: str) -> None:
        self.net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, img: np.ndarray, gt: np.ndarray) -> float:
        t = lambda a: (  # noqa: E731
            torch.from_numpy(a.astype(np.float32) / 127.5 - 1)[None, None]
            .repeat(1, 3, 1, 1)
            .to(self.dev)
        )
        return float(self.net(t(img), t(gt)))


@torch.no_grad()
def evaluate(smoke: bool) -> list[dict]:
    dev = "cuda"
    run = jt.Runner(dev)
    r = run.r
    lv = LpipsVgg(dev)
    c = slice(B, -B)
    rows = []
    for cond in (*ood.NOISE_CONDS, *ood.BLUR_CONDS):
        paths = ood.make_cond(cond)[: 2 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100)).astype(np.float64)
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            imgs = {}
            for k in jt.PRED:
                model = r.models[k][0]
                imgs[f"{k}|C"] = ri.restore(model, r.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
                imgs[f"{k}|D"] = ri.restore(
                    model, r.d, y, t_hat, s_tot, lam, f"最後は外す（α={nf.ALPHAS[k]}）"
                )[0]
                imgs[f"{k}|E"] = run.final(k, y, t_hat, n)
            tt = torch.full((1,), t_hat, dtype=torch.long, device=dev)
            m = {}
            for key, v in imgs.items():
                u8 = to_uint8(v[0])
                img = u8.astype(np.float64)
                x = torch.from_numpy(u8.astype(np.float32) / 127.5 - 1)[None, None].to(dev)
                res = (r.d.blur(x, tt) - y)[0, 0, c, c]
                m[key] = {
                    **band_stats(img, gt),
                    **edges(img[c, c], gt[c, c]),
                    "gmsd": gmsd(img[c, c], gt[c, c]),
                    "lpips_vgg": lv(img[c, c], gt[c, c]),
                    "consist": float(res.pow(2).mean().sqrt()) / s_tot,
                }
            rows.append(
                {
                    "cond": cond,
                    "stem": p.stem,
                    "rl_on": {k: float(r.d.sigmas[t_hat]) >= nf.S0[k] for k in jt.PRED},
                    "m": m,
                }
            )
        print(f"  {cond} 完了（{len(paths)} 枚）", flush=True)
    return rows


def report(rows: list[dict], smoke: bool) -> str:
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    L = [
        "# RL-DC の効果を別の指標で見る（2026-11-28）",
        "",
        "§61 と同じ条件・画像。E − C（提案手法 − RL-DC なし）の平均と、改善した画像の割合（括弧）。"
        "† は Wilcoxon で p < 0.01。指標の向き: ↑ 大きいほど良い、↓ 小さいほど良い。",
        "観測との差 / 推定した雑音 は 1 に近いほど観測と雑音の範囲で合う（ボケの形が違う条件では参考）。",
        "",
    ]
    for k in jt.PRED:
        L += [f"## {jt.PRED[k]}", ""]
        head = "| 条件 | RL-DC を使った割合 | " + " | ".join(
            f"{v[0]}{'↑' if v[1] > 0 else '↓' if v[1] < 0 else ''}" for v in METRICS.values()
        )
        L += [head + " |", "|" + "---|" * (len(METRICS) + 2)]
        for cond in conds:
            rs = [r for r in rows if r["cond"] == cond]
            on = np.mean([r["rl_on"][k] for r in rs])
            cells = []
            for mk, (_name, sign) in METRICS.items():
                cc = np.array([r["m"][f"{k}|C"][mk] for r in rs])
                ee = np.array([r["m"][f"{k}|E"][mk] for r in rs])
                d = ee - cc
                if mk == "consist":
                    cells.append(f"{cc.mean():.2f} → {ee.mean():.2f}")
                    continue
                better = np.mean(d * sign > 0) * 100
                sig = ""
                if len(d) >= 6 and np.any(d != 0):
                    sig = "†" if wilcoxon(d).pvalue < 0.01 else ""
                cells.append(f"{d.mean():+.4f}{sig}（{better:.0f} %）")
            L.append(f"| {cond}（{len(rs)}） | {on * 100:.0f} % | " + " | ".join(cells) + " |")
        L.append("")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    path = OUT / f"per_image{sfx}.json"
    if a.report:
        rows = json.loads(path.read_text("utf-8"))
    else:
        rows = evaluate(a.smoke)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    print(report(rows, a.smoke))


if __name__ == "__main__":
    main()
