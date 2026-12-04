"""画像フォルダの読み込みと前処理。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_images(directory: str | Path) -> list[Path]:
    """フォルダ直下の画像ファイルをファイル名順で返す。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"画像フォルダが見つかりません: {directory}")
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)


def build_transform(img_size: int) -> transforms.Compose:
    """グレースケール画像を img_size 四方にリサイズし [-1, 1] に正規化する変換。"""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )


def load_image(path: str | Path, img_size: int) -> torch.Tensor:
    """画像 1 枚を読み込み、形状 (1, H, W)・値域 [-1, 1] のテンソルにする。"""
    return build_transform(img_size)(Image.open(path).convert("L"))


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1, 1] のテンソル (1,H,W) または (H,W) を uint8 画像配列に変換する。"""
    x = torch.clamp(x.detach().cpu(), -1.0, 1.0)
    x = (x + 1.0) / 2.0
    return (x.squeeze().numpy() * 255.0).clip(0, 255).astype(np.uint8)


def read_file_list(directory: str | Path, list_file: str | Path) -> list[Path]:
    """ファイル名の一覧（1 行 1 ファイル、# 以降はコメント）を directory 内のパスにする。"""
    directory = Path(directory)
    names = []
    for line in Path(list_file).read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            names.append(name)
    paths = [directory / n for n in names]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"一覧にあるが存在しないファイル {len(missing)} 件: {missing[:3]}")
    return paths


class ImageFolderDataset(Dataset):
    """フォルダ内の画像をグレースケール（channels=1）またはカラー（channels=3）で読み込むデータセット。"""

    def __init__(
        self,
        directory: str | Path,
        img_size: int,
        list_file: str | Path | None = None,
        preload: bool = False,
        keep_aspect: bool = False,
        augment: bool = False,
        seed: int = 0,
        channels: int = 1,
        resize_short_max: int | None = None,
    ) -> None:
        """
        Args:
            directory: 画像フォルダ。
            img_size: リサイズ後の一辺。
            list_file: 使うファイル名の一覧。None ならフォルダ内の全画像。
            preload: True なら最初に全画像を前処理してメモリに置く（値は読み込みごとに処理する場合と同一）。
                4,683 枚 × 100×100 で約 190MB。Windows 側のドライブからの読み込みが遅く、
                DataLoader の作業プロセスごとのメモリで WSL のメモリが足りなくなるのを避ける。
            keep_aspect: True なら縦横比を保って短辺を img_size に縮小し、img_size 四方をランダムな位置で切り抜く
                （False は縦横比を変えて img_size 四方に縮小。2026-10-19 より前の学習はすべて False）。
            augment: True なら左右反転と 90° 回転の 8 通りからランダムに 1 つを加える。
            seed: keep_aspect・augment の乱数のシード（専用の generator を使い、学習の他の乱数に影響しない）。
            channels: 1 ならグレースケール（PIL の "L"）、3 なら RGB で読む（2026-11-17、カラー化の検討）。
            resize_short_max: keep_aspect=True のとき、短辺を img_size ではなく min(元の短辺, resize_short_max) に
                縮小してから img_size 四方を切り抜く（拡大はしない）。高解像度の学習（256 四方の切り出し）用（2026-11-28）。
        """
        self.paths = read_file_list(directory, list_file) if list_file else list_images(directory)
        if not self.paths:
            raise FileNotFoundError(f"画像がありません: {directory}")
        if channels not in (1, 3):
            raise ValueError(f"channels は 1 か 3: {channels}")
        self.mode = "L" if channels == 1 else "RGB"
        self.img_size = img_size
        self.keep_aspect = keep_aspect
        self.augment = augment
        self.rng = torch.Generator().manual_seed(seed)
        self.resize_short_max = resize_short_max
        if keep_aspect and resize_short_max is not None:
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5,), std=(0.5,)),
                ]
            )
        elif keep_aspect:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(img_size, antialias=True),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5,), std=(0.5,)),
                ]
            )
        else:
            self.transform = build_transform(img_size)
        self.cache: torch.Tensor | list[torch.Tensor] | None = None
        if preload:
            loaded = [self._load(i) for i in range(len(self.paths))]
            self.cache = loaded if keep_aspect else torch.stack(loaded)

    def _load(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as img:
            img = img.convert(self.mode)
            if self.keep_aspect and self.resize_short_max is not None:
                short = min(img.size)
                if short < self.img_size:
                    raise ValueError(f"短辺が {self.img_size} 未満: {self.paths[index]}")
                if short > self.resize_short_max:
                    s = self.resize_short_max / short
                    size = (round(img.width * s), round(img.height * s))
                    img = img.resize(size, Image.Resampling.BICUBIC, reducing_gap=3.0)
            return self.transform(img)

    def _randint(self, n: int) -> int:
        return int(torch.randint(n, (1,), generator=self.rng))

    def _random_view(self, x: torch.Tensor) -> torch.Tensor:
        if self.keep_aspect:
            h, w = x.shape[-2:]
            i, j = self._randint(h - self.img_size + 1), self._randint(w - self.img_size + 1)
            x = x[..., i : i + self.img_size, j : j + self.img_size]
        if self.augment:
            x = torch.rot90(x, self._randint(4), dims=(-2, -1))
            if self._randint(2):
                x = torch.flip(x, dims=(-1,))
        return x.contiguous()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        x = self.cache[index] if self.cache is not None else self._load(index)
        if self.keep_aspect or self.augment:
            x = self._random_view(x)
        return x
