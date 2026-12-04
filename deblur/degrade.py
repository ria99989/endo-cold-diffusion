"""クリーン画像からボケ＋ノイズの劣化画像を作る（評価・検証用）。

M1/ablation_study/blur_make_ab.py と同じ処理（グレースケール化 → 100×100 に antialias 縮小 →
[-1,1] 正規化 → σ のガウシアンボケ（カーネル 101、reflect）→ ガウスノイズ → クランプ → PNG 保存）。
ノイズはファイル名ごとに決まる乱数で生成するので、処理順や対象の一部だけを作り直しても同じ画像になる。

例:
    # val の劣化画像（ノイズ 0.02）
    python -m deblur.degrade --input-dir data/train_images --files splits/val_select.txt \
        --noise 0.02 --out derived/val_select_sigma2.0_noise0.02
    # テスト（EDD2020）のノイズ強度を変えた版
    python -m deblur.degrade --input-dir data/EDD2020/originalImages --noise 0.05 \
        --out derived/edd_sigma2.0_noise0.05

ノイズの強さは [-1,1] 尺度の標準偏差（0.02 は [0,1] 尺度で 1%、8bit で約 2.6 階調）。
出力先は derived/（git 管理外）。元データには書き込まない。
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from deblur.data import list_images, load_image, read_file_list, to_uint8
from deblur.diffusion import BlurringDiffusion


def degrade_folder(
    input_dir: Path,
    out_dir: Path,
    sigma: float,
    noise: float,
    seed: int,
    img_size: int = 100,
    files: Path | None = None,
) -> int:
    """劣化画像を out_dir に書き、枚数を返す。"""
    paths = read_file_list(input_dir, files) if files else list_images(input_dir)
    diffusion = BlurringDiffusion(sigma, sigma, 1)  # σ 固定の 1 段（カーネル・パディングは同一）
    t = torch.zeros(1, dtype=torch.long)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in tqdm(paths, desc=f"degrade σ={sigma} noise={noise}"):
        x = load_image(p, img_size).unsqueeze(0)
        y = diffusion.blur(x, t)
        if noise > 0:
            g = torch.Generator().manual_seed(seed + zlib.crc32(p.name.encode()))
            y = y + torch.randn(y.shape, generator=g) * noise
        Image.fromarray(to_uint8(y[0]), mode="L").save(out_dir / f"{p.stem}.png", format="PNG")
    (out_dir / "README.txt").write_text(
        f"input_dir={input_dir}\nfiles={files}\nsigma={sigma}\nnoise={noise}\nseed={seed}\n"
        f"img_size={img_size}\ncount={len(paths)}\n",
        encoding="utf-8",
    )
    return len(paths)


def main() -> None:
    """コマンドライン入口。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--files", type=Path, help="対象のファイル名の一覧（省略時は全画像）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    n = degrade_folder(
        args.input_dir, args.out, args.sigma, args.noise, args.seed, files=args.files
    )
    print(f"✅ {n} 枚 → {args.out}")


if __name__ == "__main__":
    main()
