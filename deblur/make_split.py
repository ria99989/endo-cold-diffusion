"""学習データを train / val に分割し、ファイル名の一覧を splits/ に書き出す（元データは変更しない）。

ほぼ同じ画像（dataset_check と同じ dHash、ハミング距離 ≤ threshold）は同じグループにまとめ、
グループ単位で振り分ける。重複画像が train と val に分かれてリークするのを防ぐため。

例:
    python -m deblur.make_split --train-dir data/train_images --val-ratio 0.1 --seed 42

出力:
    splits/train.txt       学習に使うファイル名
    splits/val.txt         検証に使うファイル名（ハイパーパラメータ・サンプリング方法の選択用）
    splits/val_select.txt  val から選んだ一部（推論が重い条件の比較用）
"""

from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from deblur.data import list_images
from deblur.dataset_check import _POPCOUNT, dhash

SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"


def group_near_duplicates(paths: list[Path], threshold: int) -> list[list[Path]]:
    """dHash の距離が threshold 以下の画像を Union-Find でまとめたグループを返す。"""
    hashes = []
    for p in tqdm(paths, desc="hashing"):
        with Image.open(p) as img:
            hashes.append(dhash(img))
    h = np.stack(hashes)
    parent = list(range(len(paths)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(paths)):
        dist = _POPCOUNT[np.bitwise_xor(h[i + 1 :], h[i])].sum(axis=1)
        for j in np.nonzero(dist <= threshold)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    groups: dict[int, list[Path]] = {}
    for i, p in enumerate(paths):
        groups.setdefault(find(i), []).append(p)
    return list(groups.values())


def write_list(path: Path, names: list[str], header: str) -> None:
    """ファイル名の一覧を書く（先頭にコメントで作り方を残す）。"""
    path.write_text(header + "\n".join(sorted(names)) + "\n", encoding="utf-8")


def main() -> None:
    """コマンドライン入口。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--select-size", type=int, default=100, help="val_select.txt の枚数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=int, default=20)
    args = parser.parse_args()

    paths = list_images(args.train_dir)
    groups = group_near_duplicates(paths, args.threshold)
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    target = round(len(paths) * args.val_ratio)
    val: list[str] = []
    train: list[str] = []
    for g in groups:
        (val if len(val) < target else train).extend(p.name for p in g)
    select = sorted(rng.sample(sorted(val), min(args.select_size, len(val))))

    header = (
        f"# 作成: {date.today()} / python -m deblur.make_split --train-dir {args.train_dir} "
        f"--val-ratio {args.val_ratio} --seed {args.seed} --threshold {args.threshold}\n"
        f"# 全 {len(paths)} 枚、近似重複グループ {len(groups)} 個"
        f"（2 枚以上のグループ {sum(len(g) > 1 for g in groups)} 個）をグループ単位で分割\n"
    )
    SPLITS_DIR.mkdir(exist_ok=True)
    write_list(SPLITS_DIR / "train.txt", train, header)
    write_list(SPLITS_DIR / "val.txt", val, header)
    write_list(SPLITS_DIR / "val_select.txt", select, header + "# val.txt から無作為に選んだ一部\n")
    print(header)
    print(f"train {len(train)} 枚 / val {len(val)} 枚 / val_select {len(select)} 枚 → {SPLITS_DIR}")


if __name__ == "__main__":
    main()
