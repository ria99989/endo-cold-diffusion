"""観測ノイズの推定と、推定値に応じた更新式の係数 λ（carry）の決定。

ボケ画像は高周波成分がほとんど残っていないため、高周波に現れる成分はほぼノイズとみなせる。
ノイズの標準偏差はウェーブレット係数の中央絶対偏差から推定する（Donoho & Johnstone, 1994。
skimage.restoration.estimate_sigma の実装）。8bit 保存による量子化誤差（標準偏差 Δ/√12）は
ノイズとして推定に含まれてしまうため差し引く。

λ は「S ステップ後に残る観測ノイズ λ^(S−1)·σ が許容量 τ 以下になる」最大の値とする:
    λ = min(1, (τ / σ)^(1/(S−1)))
σ ≤ τ（ノイズがない・小さい）なら λ=1 で、Cold Diffusion の元の更新式（Algorithm 2）に戻る。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from skimage.restoration import estimate_sigma

# 8bit 量子化誤差の標準偏差を [-1,1] 尺度で表したもの（1 階調 = 2/255、一様分布の標準偏差は Δ/√12）
QUANTIZATION_STD = (2.0 / 255.0) / math.sqrt(12.0)


def estimate_noise_std(x: torch.Tensor, subtract_quantization: bool = True) -> torch.Tensor:
    """[-1,1] の画像バッチ (B,1,H,W) から観測ノイズの標準偏差（[-1,1] 尺度）を画像ごとに推定する。"""
    out = []
    for img in x.detach().cpu().numpy():
        sigma01 = float(estimate_sigma(np.squeeze((img + 1.0) / 2.0)))  # [0,1] 尺度
        sigma = 2.0 * sigma01
        if subtract_quantization:
            sigma = math.sqrt(max(sigma**2 - QUANTIZATION_STD**2, 0.0))
        out.append(sigma)
    return torch.tensor(out, dtype=x.dtype, device=x.device)


def carry_from_noise(sigma: torch.Tensor, num_steps: int, tau: float) -> torch.Tensor:
    """推定ノイズ σ から λ を決める（形状 (B,1,1,1)。更新式にそのまま掛けられる）。"""
    exponent = 1.0 / max(num_steps - 1, 1)
    lam = torch.where(
        sigma > tau, (tau / sigma.clamp(min=1e-12)) ** exponent, torch.ones_like(sigma)
    )
    return lam.clamp(max=1.0).view(-1, 1, 1, 1)
