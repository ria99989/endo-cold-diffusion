"""画像復元・セグメンテーションの評価指標。"""

from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    """uint8 画像同士の PSNR [dB]。"""
    return float(peak_signal_noise_ratio(gt, pred, data_range=255))


def ssim(gt: np.ndarray, pred: np.ndarray) -> float:
    """uint8 グレースケール画像同士の SSIM。"""
    return float(structural_similarity(gt, pred, data_range=255))


class LPIPSMetric:
    """LPIPS（AlexNet）。グレースケールは 3 チャネルに複製して計算する。"""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        import lpips  # 読み込みが重いため遅延 import

        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    def _prep(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)
        if x.ndim == 2:
            x = x.unsqueeze(0).repeat(3, 1, 1)
        return x.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def __call__(self, gt: np.ndarray, pred: np.ndarray) -> float:
        return float(self.model(self._prep(gt), self._prep(pred)).item())


def miou(
    gt: np.ndarray, pred: np.ndarray, num_classes: int, ignore_index: int | None = None
) -> float:
    """クラス ID マスク同士の mean IoU。GT・予測の両方に現れないクラスは平均から除く。

    Args:
        gt: 正解ラベルマスク（整数）。
        pred: 予測ラベルマスク（整数、gt と同形状）。
        num_classes: クラス数。
        ignore_index: 評価から除外するラベル（境界など）。
    """
    valid = np.ones_like(gt, dtype=bool) if ignore_index is None else gt != ignore_index
    ious = []
    for c in range(num_classes):
        g = (gt == c) & valid
        p = (pred == c) & valid
        union = np.logical_or(g, p).sum()
        if union == 0:
            continue
        ious.append(np.logical_and(g, p).sum() / union)
    return float(np.mean(ious)) if ious else float("nan")
