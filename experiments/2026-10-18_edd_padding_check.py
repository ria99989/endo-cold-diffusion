"""EDD2020 386 枚（旧 blur_make_ab.py）で PSNR が低い原因の確認: ボケの端の処理（replicate と reflect）（2026-10-18）。

旧スクリプトは replicate パディング・カーネル 21、手法（deblur.diffusion）は reflect パディング・カーネル 101。
同じ GT・同じ雑音（derived/edd_sigma2.0_noise0.02 と同じ乱数）で、パディングだけを replicate に変えた画像を作り、
最終版（推定値）と oracle の PSNR を、全体と端 8 画素を除いた中央で比べる。
画像は 4 枚おき 97 枚（splits/edd_sweep.txt）。
出力: results/edd_padding_check/summary.json、replicate の画像は derived/edd_sigma2.0_noise0.02_replicate/
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import importlib.util  # noqa: E402

from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "journal_tables", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)

GT = ROOT / "data/EDD2020/originalImages"
OLD = ROOT / "data/synthetic_blurry_dataset/sigma_2.0_EDD_noisy"
NEW = ROOT / "derived/edd_sigma2.0_noise0.02"
REP = ROOT / "derived/edd_sigma2.0_noise0.02_replicate"
OUT = ROOT / "results/edd_padding_check"
B = 8


def make_replicate(names: list[str]) -> None:
    """degrade.py と同じ GT・雑音で、パディングだけ replicate にする。"""
    d = BlurringDiffusion(2.0, 2.0, 1)
    k = d.get_gaussian_kernel(d.sigmas[0])
    p = d.kernel_size // 2
    REP.mkdir(parents=True, exist_ok=True)
    for n in names:
        x = load_image(GT / f"{n}.jpg", 100).unsqueeze(0)
        y = F.conv2d(F.pad(x, (p, p, p, p), mode="replicate"), k)
        g = torch.Generator().manual_seed(0 + zlib.crc32(f"{n}.jpg".encode()))
        y = y + torch.randn(y.shape, generator=g) * 0.02
        Image.fromarray(to_uint8(y[0]), mode="L").save(REP / f"{n}.png")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255.0**2 / np.mean((a.astype(float) - b.astype(float)) ** 2)))


@torch.no_grad()
def main() -> None:
    set_seed(0)
    names = [p.stem for p in read_file_list(NEW, ROOT / "splits/edd_sweep.txt")]
    make_replicate(names)
    run = jt.Runner("cuda")
    res: dict = {}
    for sname, folder in (("reflect（手法と同じ）", NEW), ("replicate（同じ雑音）", REP), ("旧 386 枚", OLD)):
        acc: dict = {}
        ts = []
        for n in names:
            y = load_image(folder / f"{n}.png", 100).unsqueeze(0).to("cuda")
            gt = load_gray(GT / f"{n}.jpg", (100, 100))
            t_hat, n_hat = run.r.est.estimate(y, jt.tc.T)
            t_hat, n_hat = int(t_hat[0]), float(n_hat[0])
            ts.append(t_hat)
            outs = {"input": to_uint8(y[0])}
            for k in jt.PRED:
                outs[f"{k}_est"] = to_uint8(run.final(k, y, t_hat, n_hat)[0])
                outs[f"{k}_oracle"] = to_uint8(run.final(k, y, 49, 0.02)[0])
            outs["nafnet"] = to_uint8(run.r.models["nafnet"][0](y)[0])
            for m, img in outs.items():
                acc.setdefault(f"{m}_all", []).append(psnr(img, gt))
                acc.setdefault(f"{m}_center", []).append(psnr(img[B:-B, B:-B], gt[B:-B, B:-B]))
        res[sname] = {"t_hat_mean": float(np.mean(ts)), **{k: float(np.mean(v)) for k, v in acc.items()}}
        print(sname, json.dumps(res[sname], ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
