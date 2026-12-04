"""査読者 1 の 1 への回答用: 正解（GT）・ボケ画像（BI）・元の Cold Diffusion（CD）・提案手法（PM）の比較図（2026-11-26）。

回答の方針（会議用 Word の赤字）: 「Supplementary information で GT, BI, CD, PM を比較する。Zoom して比較も。
CD と PM の結果が同程度となるケースもあるが、○○の条件の下では PM によって……CD の限界を超えることができる」。

CD: 時刻の対応を保った 5 ステップ・λ=1・RL-DC なし（Bansal らの更新式そのまま。表 3 の "5 steps, λ = 1"）。
PM: 提案手法（適応 λ＋ボケの強さに応じた RL-DC）。どちらも同じ予測ネットワーク・同じ推定ネットワークの t̂。
テスト: 雑音の強さの集合（EDD2020 の 97 枚、σ=2.0、experiments/2026-10-16_noise_final.py と同じ画像・同じ設定）の
  雑音 0（CD と PM がほぼ同じ）、0.05（学習の範囲の上限）、0.1（学習の範囲の 2 倍）。
画像の選び方: 各雑音で、PM による LPIPS の改善（CD − PM）が 97 枚の中央値になる画像（都合のよい例を選ばないため）。
拡大の場所: 32×32 の窓で、CD の二乗誤差の和 − PM の二乗誤差の和 が最大の場所（PM が最も改善した場所。選び方を図の説明に書く）。
予測ネットワークは時刻条件付き NAFNet（表 2 で LPIPS が最良の方）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-26_cd_vs_pm_examples.py
出力: figures/journal/cd_vs_pm_examples.{pdf,png,tif}、results/cd_vs_pm_examples/result.json
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.plotting import apply_paper_style, save_figure  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み）"
_spec = importlib.util.spec_from_file_location("nf", ROOT / "experiments/2026-10-16_noise_final.py")
nf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nf)
tc, ri = nf.tc, nf.ri

KEY = "tcnaf_indep"  # --key unet_v2 で改良 TransUNet（σn = 0.1 で CD が大きく崩れる方）
NOISES = ("0.0", "0.05", "0.1")
WIN = 32
OUT_JSON = ROOT / "results/cd_vs_pm_examples/result.json"
FIG = ROOT / "figures/journal/cd_vs_pm_examples"


def pick(rows: list[dict], noise: str) -> str:
    rr = [x for x in rows if x["noise"] == noise]
    gain = np.array([x["m"][f"{KEY}|RL-DC なし・λ=1"][2] - x["m"][f"{KEY}|最終版"][2] for x in rr])
    i = int(np.argsort(gain)[len(gain) // 2])
    return rr[i]["stem"]


@torch.no_grad()
def restore_pair(stem: str, noise: str, dev: str, est, model, d) -> dict:
    p = next(q for q in nf.files_of(noise) if q.stem == stem)
    y = load_image(p, 100).unsqueeze(0).to(dev)
    t_hat, n_hat = est.estimate(y, tc.T)
    t_hat, n = int(t_hat[0]), float(n_hat[0])
    s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
    lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
    cd = ri.restore(model, d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
    on = float(d.sigmas[t_hat]) >= nf.S0[KEY]
    variant = f"最後は外す（α={nf.ALPHAS[KEY]}）" if on else "RL-DC なし"
    pm = ri.restore(model, d, y, t_hat, s_tot, lam, variant)[0]
    gt = load_gray(tc.EDD_GT / f"{stem}.jpg", (100, 100))
    return {
        "gt": gt,
        "bi": to_uint8(y[0]),
        "cd": to_uint8(cd[0]),
        "pm": to_uint8(pm[0]),
        "lambda": float(lam.view(-1)[0]),
        "rl_on": on,
        "sigma_hat": float(d.sigmas[t_hat]),
        "noise_hat": n,
    }


def zoom_box(gt, cd, pm, border: int = 8) -> tuple[int, int]:
    e_cd = (cd.astype(float) - gt) ** 2
    e_pm = (pm.astype(float) - gt) ** 2
    g = uniform_filter(e_cd - e_pm, size=WIN, mode="constant")
    h = WIN // 2
    g[: border + h, :] = -np.inf
    g[-(border + h) :, :] = -np.inf
    g[:, : border + h] = -np.inf
    g[:, -(border + h) :] = -np.inf
    cy, cx = np.unravel_index(np.argmax(g), g.shape)
    return int(cy - h), int(cx - h)


def main() -> None:
    global KEY, FIG, OUT_JSON
    if "--key" in sys.argv:
        KEY = sys.argv[sys.argv.index("--key") + 1]
        FIG = FIG.with_name(f"{FIG.name}_{KEY}")
        OUT_JSON = OUT_JSON.with_name(f"result_{KEY}.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((ROOT / "results/noise_final/rows.json").read_text(encoding="utf-8"))[1:]
    d = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)
    est = build_model("estimator").to(dev).eval()
    est.load_state_dict(
        torch.load(
            tc.find_run("estimator") / "checkpoints/last.pt", map_location=dev, weights_only=True
        )
    )
    model = tc.load_model(KEY, dev)[0]
    sc = tc.Scorer(dev, border=8)

    def score(gt, img) -> list[float]:
        sc.acc.clear()
        sc.add("x", gt, img)
        return [sc.acc["x"][i][0] for i in range(3)]

    picks, res = {}, {}
    for nz in NOISES:
        stem = pick(rows, nz)
        r = restore_pair(stem, nz, dev, est, model, d)
        y0, x0 = zoom_box(r["gt"], r["cd"], r["pm"])
        r["box"] = (y0, x0)
        r["scores"] = {k: score(r["gt"], r[k]) for k in ("bi", "cd", "pm")}
        picks[nz] = r
        res[nz] = {
            "stem": stem,
            "box_yx": [y0, x0],
            **{k: r[k] for k in ("lambda", "rl_on", "sigma_hat", "noise_hat")},
            "scores": r["scores"],
        }
        print(nz, stem, r["scores"], flush=True)

    apply_paper_style("journal")
    cols = [("gt", "GT"), ("bi", "Blurred input"), ("cd", "Cold Diffusion"), ("pm", "Proposed")]
    fig, axes = plt.subplots(2 * len(NOISES), 4, figsize=(174 / 25.4, 174 / 25.4 * 1.5))
    for i, nz in enumerate(NOISES):
        r = picks[nz]
        y0, x0 = r["box"]
        for j, (k, name) in enumerate(cols):
            a, z = axes[2 * i, j], axes[2 * i + 1, j]
            a.imshow(r[k], cmap="gray", vmin=0, vmax=255)
            a.add_patch(Rectangle((x0, y0), WIN, WIN, fill=False, ec="#E69F00", lw=0.8))
            z.imshow(
                r[k][y0 : y0 + WIN, x0 : x0 + WIN],
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
            )
            for ax in (a, z):
                ax.set_xticks([])
                ax.set_yticks([])
            if i == 0:
                a.set_title(name)
            if k != "gt":
                s = r["scores"][k]
                z.set_xlabel(f"{s[0]:.2f} / {s[2]:.3f}")
            if j == 0:
                a.set_ylabel(f"$\\sigma_n$ = {nz}")
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save_figure(fig, str(FIG), artwork="combination")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
