"""端のパディングを使わないテスト集合を作る（ESM 2 の画像全体の値用、2026-10-22）。

研究メモ §41。今のテスト集合は 100×100 の画像を reflect パディングしてぼかしており、手法の D と端の処理が同じなので、
画像全体の PSNR が提案手法に有利になる（§35・§36）。ここでは EDD2020 の画像を (100 + 2·MARGIN) 四方に縮小して
ぼかし、中央の 100×100 を切り出す。端の画素も本物の周囲の画素から作られるので、どの手法の端の処理とも一致しない。
正解画像も同じ縮小画像の中央 100×100 にする（今のテスト集合の正解とは視野が少し狭い）。

雑音は今の集合と同じ乱数（同じ形・同じシード）で切り出し後の 100×100 に加えるので、端以外の条件は今の集合と同じ。
MARGIN = 12 画素は、最も広いカーネル（σ = 2.0 のガウシアン、長軸 2.0 の楕円）の 6σ、動きボケ 13 px の半分より広い。

集合（journal_tables の test_sets() と同じ画像・同じ条件）:
  主な集合 386 枚（σ=2.0・雑音 0.02）、雑音 0.05（97 枚）、ボケ σ=0.75〜2.0（各 40 枚、雑音 0.02）、
  学習に無いボケ 6 種（各 40 枚、角度と雑音は experiments/2026-10-04_blur_mismatch.py と同じ乱数）

実行: python experiments/2026-10-22_nopad_tests.py
出力: derived/nopad/gt/<stem>.png（正解）、derived/nopad/<集合>/<stem>.png（劣化画像）
"""

from __future__ import annotations

import importlib.util
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "blur_mismatch", ROOT / "experiments/2026-10-04_blur_mismatch.py"
)
bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bm)

SIZE = 100
MARGIN = 12
BIG = SIZE + 2 * MARGIN
EDD = ROOT / "data/EDD2020/originalImages"
OUT = ROOT / "derived/nopad"
SIGMAS = ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0")
UNSEEN = ("iso1.5", "aniso2.0_0.75", "aniso1.5_1.0", "motion5", "motion9", "motion13")


def stems_to_jpg(list_file: Path) -> list[Path]:
    """一覧（.png や .jpg の名前）を EDD2020 の元画像（.jpg）にする。"""
    names = [
        ln.split("#", 1)[0].strip() for ln in list_file.read_text(encoding="utf-8").splitlines()
    ]
    return [EDD / f"{Path(n).stem}.jpg" for n in names if n]


def sets() -> list[tuple[str, list[Path], str, float]]:
    """（出力フォルダ名、元画像、ボケ（"gauss:σ" か blur_mismatch の条件名）、雑音）"""
    all_edd = sorted(EDD.glob("*.jpg"))
    sweep, blind = (stems_to_jpg(ROOT / f"splits/{n}.txt") for n in ("edd_sweep", "edd_blind40"))
    out = [("main_sigma2.0_noise0.02", all_edd, "gauss:2.0", 0.02)]
    out.append(("noise0.05", sweep, "gauss:2.0", 0.05))
    out += [(f"sigma{s}", blind, f"gauss:{s}", 0.02) for s in SIGMAS]
    out += [(f"unseen_{c}", blind, c, bm.NOISE) for c in UNSEEN]
    return out


def crop(x: torch.Tensor) -> torch.Tensor:
    return x[..., MARGIN:-MARGIN, MARGIN:-MARGIN]


def blur_gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """deblur.degrade と同じ演算（カーネル 101、reflect）。パディングは切り出す部分に届かない。"""
    return BlurringDiffusion(sigma, sigma, 1).blur(x, torch.zeros(1, dtype=torch.long))


def blur_kernel(x: torch.Tensor, kernel: np.ndarray) -> torch.Tensor:
    k = torch.from_numpy(kernel).float()[None, None]
    p = kernel.shape[0] // 2
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k)


def noise_for(blur: str, noise: float, name: str) -> torch.Tensor:
    """今の集合と同じ雑音（deblur.degrade は seed 0 + crc32(ファイル名)、blur_mismatch は crc32("noise/条件/stem")）。"""
    if blur.startswith("gauss:"):
        g = torch.Generator().manual_seed(0 + zlib.crc32(name.encode()))
    else:
        g = torch.Generator().manual_seed(zlib.crc32(f"noise/{blur}/{Path(name).stem}".encode()))
    return torch.randn((1, 1, SIZE, SIZE), generator=g) * noise


def main() -> None:
    gt_dir = OUT / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(EDD.glob("*.jpg")):
        # 評価の正解は今と同じく PIL バイリニアで縮小（deblur.evaluate.load_gray）し、中央を切り出す
        Image.fromarray(load_gray(p, (BIG, BIG))[MARGIN:-MARGIN, MARGIN:-MARGIN]).save(
            gt_dir / f"{p.stem}.png"
        )
    for folder, paths, blur, noise in sets():
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        for p in paths:
            x = load_image(p, BIG).unsqueeze(0)
            if blur.startswith("gauss:"):
                y = blur_gauss(x, float(blur.split(":")[1]))
            else:
                y = blur_kernel(x, bm.make_kernel(blur, p.stem)[0])
            y = crop(y) + noise_for(blur, noise, p.name)
            Image.fromarray(to_uint8(y[0]), mode="L").save(d / f"{p.stem}.png")
        (d / "README.txt").write_text(
            f"source={EDD}\nresize={BIG} → 中央 {SIZE} を切り出し（パディングなし）\nblur={blur}\n"
            f"noise={noise}\ncount={len(paths)}\nscript=experiments/2026-10-22_nopad_tests.py\n",
            encoding="utf-8",
        )
        print(f"✅ {d}（{len(paths)} 枚）", flush=True)


if __name__ == "__main__":
    main()
