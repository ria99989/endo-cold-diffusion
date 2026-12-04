"""場所で変わるボケに、場所ごとの PSF を使う RL-DC（2026-12-02、研究メモ §99、ユーザーの依頼）。

§94 で、画像の上から下へ σ = 0.5 → 2.0 と変わるボケでは、推定器が画像全体で 1 つの σ しか出せず、提案手法の LPIPS の優位がほぼ無くなった。
RL-DC の PSF を場所ごとに変える（予測ネットワーク・開始時刻・ぼかし直し D は画像全体で 1 つのまま）。

場所で変わるぼかしの近似（出典: Nagy & O'Leary, SIAM J. Sci. Comput. 1998、doi:10.1137/S106482759528507X。
Hirsch et al., CVPR 2010、doi:10.1109/CVPR.2010.5540158）:
  H x = Σ_k W_k ⊙ (G_k * x)、H^T v = Σ_k G_k * (W_k ⊙ v)（G_k は対称なガウシアン、W_k は場所ごとの重みで Σ_k W_k = 1）。
  RL 法の更新は x ← x ⊙ H^T(y / Hx) / H^T(1)。σ の段階は 0.25 刻み（0.25〜2.5）、W_k は σ の地図を段階の間で線形に分ける。
PSF の場:
  真の場    テスト画像を作ったときの σ（行ごとに 0.5 → 2.0、experiments/2026-12-01_realistic_blur.py の varying と同じ）。
  推定した場  推定器を 48×48 の切り出し（16 画素おき）に使い、σ̂ を切り出しの中心に置いて双線形に補間した地図
            （局所的にボケの強さを推定して地図にする考え方は Zhuo & Sim, Pattern Recognit. 2011。切り出しに今の推定器を使うのは今回の考え）。
方法（時刻条件付き NAFNet・改良 TransUNet、推定した開始時刻・λ）: 論文の設定 / RL-DC なし / 全体で 1 つの推定ガウシアン / 真の場 / 推定した場。
  α ∈ {0.1, 0.5}、反復 N ∈ {10, 50}、最後以外の全てのステップ。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-02_varying_psf_rldc.py [--smoke]
出力: results/varying_psf_rldc/result{,_smoke}.json、results/varying_psf_rldc_2026-12-02{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rbl = _load("rbl", "2026-12-01_realistic_blur.py")
jt, tc, ri = rbl.jt, rbl.tc, rbl.jt.ri

OUT = ROOT / "results/varying_psf_rldc"
REPORT = ROOT / "results/varying_psf_rldc_2026-12-02.md"
SET = "場所で変わる σ=0.5→2.0"
LEVELS = [0.25 * i for i in range(1, 11)]  # 0.25〜2.5
EPS = 1e-6
PATCH, STRIDE = 48, 16
CFGS = [(a, n) for a in (0.1, 0.5) for n in (10, 50)]


class VaryingBlur:
    """場所ごとの σ の地図から、H と H^T を作る。"""

    def __init__(self, sigma_map: torch.Tensor) -> None:
        dev = sigma_map.device
        self.kernels = [rbl.kernel("gauss", s).to(dev) for s in LEVELS]
        lv = torch.tensor(LEVELS, device=dev)
        s = sigma_map.clamp(LEVELS[0], LEVELS[-1])
        idx = ((s - LEVELS[0]) / 0.25).clamp(0, len(LEVELS) - 1 - 1e-6)
        lo = idx.floor().long()
        w = idx - lo.float()
        self.weights = []
        for k in range(len(lv)):
            self.weights.append(
                ((lo == k).float() * (1 - w) + (lo == k - 1).float() * w)[None, None]
            )
        self.ht1 = self.ht(torch.ones_like(self.weights[0]))

    def h(self, x: torch.Tensor) -> torch.Tensor:
        return sum(
            W * rbl.blur(x, k) for W, k in zip(self.weights, self.kernels, strict=True) if W.any()
        )

    def ht(self, v: torch.Tensor) -> torch.Tensor:
        return sum(
            rbl.blur(W * v, k) for W, k in zip(self.weights, self.kernels, strict=True) if W.any()
        )


def rl_varying(x0: torch.Tensor, y: torch.Tensor, H: VaryingBlur, n: int) -> torch.Tensor:
    xk = torch.clamp((x0 + 1) / 2, min=EPS)
    v = torch.clamp((y + 1) / 2, min=EPS)
    for _ in range(n):
        xk = xk * H.ht(v / torch.clamp(H.h(xk), min=EPS)) / torch.clamp(H.ht1, min=EPS)
    return xk * 2 - 1


@torch.no_grad()
def restore(
    model,
    d,
    y,
    t_hat: int,
    lam,
    alpha: float,
    n_rl: int,
    H: VaryingBlur | None,
    global_sigma: float | None,
):
    steps = d.step_schedule(d.num_timesteps, ri.STEPS, t_hat)
    x = y
    for k, t_idx in enumerate(steps):
        last = k == len(steps) - 1
        t = torch.full((1,), t_idx, dtype=torch.long, device=y.device)
        x0 = model(x, t)
        s = torch.clamp(torch.quantile(x0.abs().view(1, -1), 0.99), min=1.0)
        x0 = torch.clamp(x0, -s, s) / s
        if not last and alpha > 0:
            Hk = H if H is not None else VaryingBlur(torch.full_like(y[0, 0], global_sigma))
            x0 = (1 - alpha) * x0 + alpha * rl_varying(x0, y, Hk, n_rl)
        if last:
            return x0
        x = d.blur(x0, torch.full_like(t, steps[k + 1])) + lam * (x - d.blur(x0, t))
    return x


def true_map(h: int, w: int, dev: str) -> torch.Tensor:
    return torch.linspace(0.5, 2.0, h, device=dev)[:, None].expand(h, w).contiguous()


def estimated_map(est, d, y: torch.Tensor) -> torch.Tensor:
    _, _, h, w = y.shape
    pos = list(range(0, h - PATCH + 1, STRIDE))
    grid = torch.zeros(len(pos), len(pos), device=y.device)
    for i, r in enumerate(pos):
        for j, c in enumerate(pos):
            t_hat, _ = est.estimate(y[..., r : r + PATCH, c : c + PATCH], tc.T)
            grid[i, j] = d.sigmas[int(t_hat[0])]
    # 切り出しの中心の格子から画像全体へ双線形に補間（端は最も近い値）
    m = F.interpolate(
        grid[None, None],
        size=(len(pos) * STRIDE, len(pos) * STRIDE),
        mode="bilinear",
        align_corners=True,
    )
    off = PATCH // 2 - STRIDE // 2
    full = F.pad(m, (off, w - off - m.shape[-1], off, h - off - m.shape[-2]), mode="replicate")
    return full[0, 0]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = jt.Runner("cuda")
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    res: dict = {}
    map_err = []
    paths = sorted(rbl.set_dir(SET).glob("*.png"))[: 3 if a.smoke else None]
    for k in jt.PRED:
        model = run.r.models[k][0]
        sc.acc.clear()
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to("cuda")
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n_hat = run.r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            lam = carry_from_noise(torch.tensor([n], device="cuda"), ri.STEPS, ri.TAU)
            tm = true_map(100, 100, "cuda")
            em = estimated_map(run.r.est, run.r.d, y)
            if k == "tcnaf_indep":
                map_err.append(float((em - tm).abs().mean()))
            Ht, He = VaryingBlur(tm), VaryingBlur(em)
            g = float(run.r.d.sigmas[t_hat])
            outs = {
                "論文の設定": run.final(k, y, t_hat, n),
                "RL-DC なし": restore(model, run.r.d, y, t_hat, lam, 0.0, 10, None, g),
            }
            for al, nn in CFGS:
                outs[f"全体で 1 つ α={al} N={nn}"] = restore(
                    model, run.r.d, y, t_hat, lam, al, nn, None, g
                )
                outs[f"真の場 α={al} N={nn}"] = restore(
                    model, run.r.d, y, t_hat, lam, al, nn, Ht, None
                )
                outs[f"推定した場 α={al} N={nn}"] = restore(
                    model, run.r.d, y, t_hat, lam, al, nn, He, None
                )
            for v, img in outs.items():
                sc.add(
                    v,
                    gt[c, c],
                    ((img[0, 0].clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()[c, c],
                )
        res[k] = sc.means()
        print(f"  {k} 完了", flush=True)
    res["map_mae"] = float(np.mean(map_err))
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (OUT / f"result{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    keys = ["論文の設定", "RL-DC なし"] + [
        f"{w} α={al} N={nn}" for al, nn in CFGS for w in ("全体で 1 つ", "真の場", "推定した場")
    ]
    L = [
        "# 場所で変わるボケに、場所ごとの PSF を使う RL-DC（2026-12-02、§99）",
        "",
        f"EDD2020 の 97 枚、σ = 0.5 → 2.0（上から下）、雑音 0.02。PSNR [dB] / LPIPS（中央 84×84）。推定した σ の地図の平均絶対誤差 {res['map_mae']:.3f}。",
        "参考（§94）: Restormer 35.46 / 0.1423、DDPM 50 34.44 / 0.1039。",
        "",
        "| 方法 | " + " | ".join(jt.PRED[k] for k in jt.PRED) + " |",
        "|---|" + "---|" * len(jt.PRED),
    ]
    for v in keys:
        L.append(
            f"| {v} | "
            + " | ".join(f"{res[k][v][0]:.2f} / {res[k][v][2]:.4f}" for k in jt.PRED)
            + " |"
        )
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
