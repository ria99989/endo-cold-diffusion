"""比較手法（NAFNet・Restormer）の推論。1 回のネットワークの評価でボケ画像から鮮明な画像を出す。

例:
    python -m deblur.infer_supervised --run runs/<id>_nafnet --input data/synthetic_blurry_dataset/sigma_2.0_EDD_noisy --tag test
出力: <run>/restored/<tag>/<元のファイル名>_restored.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from deblur.config import load_config
from deblur.data import list_images, load_image, read_file_list, to_uint8
from deblur.models import build_supervised


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--files", type=Path)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = load_config(args.run / "config.yaml")
    dev = "cuda"
    if cfg.train.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(cfg.train.gpu_memory_fraction)
    model = build_supervised(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    model.load_state_dict(
        torch.load(args.run / "checkpoints/last.pt", map_location=dev, weights_only=True)
    )
    out = args.run / "restored" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    paths = read_file_list(args.input, args.files) if args.files else list_images(args.input)
    with torch.no_grad():
        for p in tqdm(paths, desc=args.tag):
            y = load_image(p, cfg.data.img_size).unsqueeze(0).to(dev)
            Image.fromarray(to_uint8(model(y)[0]), mode="L").save(out / f"{p.stem}_restored.png")
    print(f"✅ 推論完了: {out}")


if __name__ == "__main__":
    main()
