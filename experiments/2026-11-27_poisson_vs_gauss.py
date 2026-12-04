"""ポアソンノイズに弱いのは、ガウスノイズで学習したため（ノイズの性質の違い）か、明るい所で学習の範囲を超えるため（局所的な強さ）かの切り分け（2026-11-27）。

全体の標準偏差をそろえたポアソンノイズとガウスノイズ（ボケは σ=2.0 のガウシアン、EDD2020 の 97 枚 = splits/edd_sweep.txt）で、
1 回の予測・元の Cold Diffusion（CD: 推定した t̂、λ=1、DC なし）・提案手法（PM）を比べる。
  ポアソンのピーク（[0,1] の明るさ 1 のときの光子数）: 10000・3000・1000・300。
  ピーク 10000・3000 は、明るい所（ボケ画像の値 > 0.2、[-1,1]）でもノイズの標準偏差が学習の最大 0.05 を超えない。
  対になるガウスノイズは、各ポアソンの集合で実測した全体の標準偏差（画像ごとの値の平均）と同じ強さ。
判断: 範囲を超えない弱いポアソンでも、同じ強さのガウスより CD（や 1 回の予測）が悪ければ「ノイズの性質の違い」が効いている。
  同程度なら、強いポアソンでの崩れは「明るい所で範囲を超えること」による。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-27_poisson_vs_gauss.py
出力: derived/ood/poisson{10000,3000}/・derived/ood/gaussmatch_p{10000,3000,1000,300}/、
      results/poisson_vs_gauss/result.json、results/poisson_vs_gauss_2026-11-27.md
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc, ri = jt.tc, jt.ri

PEAKS = (10000, 3000, 1000, 300)
OOD = ROOT / "derived/ood"
OUT = ROOT / "results/poisson_vs_gauss/result.json"
REPORT = ROOT / "results/poisson_vs_gauss_2026-11-27.md"


def stems() -> list[str]:
    return [
        Path(s.strip()).stem
        for s in (ROOT / "splits/edd_sweep.txt").read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]


def clean_blur(stem: str) -> torch.Tensor:
    d = BlurringDiffusion(2.0, 2.0, 1)
    x = load_image(ROOT / f"data/EDD2020/originalImages/{stem}.jpg", 100).unsqueeze(0)
    return d.blur(x, torch.zeros(1, dtype=torch.long))


def make_sets() -> dict:
    """ポアソンの集合と、全体の強さをそろえたガウスの集合を作り、実測のノイズの強さを返す。"""
    info = {}
    for peak in PEAKS:
        pdir = OOD / f"poisson{peak}"
        pdir.mkdir(parents=True, exist_ok=True)
        stds, bright = [], []
        for stem in stems():
            c = clean_blur(stem)
            f = pdir / f"{stem}.png"
            if not f.exists():
                g = torch.Generator().manual_seed(zlib.crc32(f"ood/poisson{peak}/{stem}".encode()))
                y01 = torch.poisson(((c + 1) / 2).clamp(0, 1) * peak, generator=g) / peak
                Image.fromarray(to_uint8((y01 * 2 - 1)[0]), mode="L").save(f, format="PNG")
            y = load_image(f, 100).unsqueeze(0)
            n = (y - c)[0, 0].numpy()
            stds.append(n.std())
            m = c[0, 0].numpy() > 0.2
            if m.sum() > 20:
                bright.append(n[m].std())
        sd = float(np.mean(stds))
        gdir = OOD / f"gaussmatch_p{peak}"
        gdir.mkdir(parents=True, exist_ok=True)
        for stem in stems():
            f = gdir / f"{stem}.png"
            if not f.exists():
                g = torch.Generator().manual_seed(
                    zlib.crc32(f"ood/gaussmatch{peak}/{stem}".encode())
                )
                c = clean_blur(stem)
                y = c + torch.randn(c.shape, generator=g) * sd
                Image.fromarray(to_uint8(y[0]), mode="L").save(f, format="PNG")
        info[peak] = {"std": sd, "bright_std": float(np.mean(bright))}
        print(f"  ピーク {peak}: 全体 {sd:.4f}、明るい所 {np.mean(bright):.4f}", flush=True)
    return info


@torch.no_grad()
def evaluate() -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info = make_sets()
    run = jt.Runner(dev)
    r = run.r
    sc = tc.Scorer(dev)
    c = slice(jt.BORDER, -jt.BORDER)
    res: dict = {"noise": info, "metrics": {}, "noise_hat": {}}
    for peak in PEAKS:
        for kind in ("poisson", "gaussmatch"):
            folder = OOD / (f"poisson{peak}" if kind == "poisson" else f"gaussmatch_p{peak}")
            nh = []
            for stem in stems():
                y = load_image(folder / f"{stem}.png", 100).unsqueeze(0).to(dev)
                gt = load_gray(tc.EDD_GT / f"{stem}.jpg", (100, 100))
                t_hat, n_hat = r.est.estimate(y, tc.T)
                t_hat, n = int(t_hat[0]), float(n_hat[0])
                nh.append(n)
                s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
                outs = {"input": y}
                for k in jt.PRED:
                    model = r.models[k][0]
                    tt = torch.full((1,), t_hat, dtype=torch.long, device=dev)
                    outs[f"{k}|1step"] = run.clip(model(y, tt))
                    outs[f"{k}|CD"] = ri.restore(model, r.d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
                    outs[f"{k}|PM"] = run.final(k, y, t_hat, n)
                for key, v in outs.items():
                    sc.add((peak, kind, key), gt[c, c], to_uint8(v[0])[c, c])
            res["noise_hat"][f"{peak}|{kind}"] = float(np.mean(nh))
            print(f"  {kind} {peak} 完了", flush=True)
    res["metrics"] = {f"{p}|{k}|{m}": v for (p, k, m), v in sc.means().items()}
    return res


def main() -> None:
    res = evaluate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    m = res["metrics"]
    L = [
        "# ポアソンノイズに弱いのはノイズの性質の違いか、局所的な強さか（2026-11-27）\n",
        "EDD2020 の 97 枚、σ=2.0。ガウスは各ポアソンと全体の標準偏差をそろえたもの。PSNR [dB] / LPIPS（中央 84×84）。",
        "「差」はポアソン − ガウス（同じ全体の強さ。負ならポアソンの方が悪い）。学習のノイズの最大は 0.05。\n",
        "| ピーク | 全体の強さ | 明るい所の強さ | 推定 σ̂n（ポアソン / ガウス） | 方法 | ガウス | ポアソン | 差（PSNR） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for peak in PEAKS:
        nz = res["noise"][peak]
        for key, name in [("input", "ボケ入力")] + [
            (f"{k}|{x}", f"{n}: {xn}")
            for k, n in jt.PRED.items()
            for x, xn in (
                ("1step", "1 回の予測"),
                ("CD", "元の Cold Diffusion"),
                ("PM", "提案手法"),
            )
        ]:
            g, p = m[f"{peak}|gaussmatch|{key}"], m[f"{peak}|poisson|{key}"]
            L.append(
                f"| {peak} | {nz['std']:.3f} | {nz['bright_std']:.3f} | {res['noise_hat'][f'{peak}|poisson']:.3f} / "
                f"{res['noise_hat'][f'{peak}|gaussmatch']:.3f} | {name} | {g[0]:.2f} / {g[2]:.3f} | {p[0]:.2f} / {p[2]:.3f} | {p[0] - g[0]:+.2f} |"
            )
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
