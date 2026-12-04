"""観測画像からボケの強さと雑音の量を推定する小さなネットワーク（案 3、2026-10-08）。

提案手法の予測ネットワークは時刻 t（＝ボケの強さ）を入力にとるため、t を知らない段階の推定は別のネットワークで行う。
NAFBlock のエンコーダで画像を 1/16 まで縮小し、画像全体の平均（GAP）から 2 つの値を出す:
  - 時刻 t/(T−1)（0〜1。ボケの強さ σ_t = σ_start + (σ_end − σ_start)·t/(T−1) と 1 対 1）
  - 雑音の標準偏差 / 0.05（[-1,1] 尺度）
動きボケ版（out_dim=4、2026-10-11）は向き（cos 2θ, sin 2θ）も出す（deblur.diffusion.MotionDiffusion）。
従来の推定（予測と探索を 3 回くり返す、deblur.blur_estimate）と MAD による雑音の推定（deblur.noise）を、ネットワーク 1 回で置き換える。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from deblur.models.nafnet import NAFBlock

NOISE_SCALE = 0.05


class DegradationEstimator(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        width: int = 32,
        enc_blocks: tuple[int, ...] = (1, 1, 2, 4),
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, width, 3, padding=1)]
        c = width
        for n in enc_blocks:
            layers += [NAFBlock(c) for _ in range(n)]
            layers.append(nn.Conv2d(c, 2 * c, 2, stride=2))
            c *= 2
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 128), nn.GELU(), nn.Linear(128, out_dim)
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """形状 (B, out_dim) の [時刻 t/(T−1), 雑音の標準偏差/0.05,（out_dim=4 なら）cos 2θ, sin 2θ] を返す。"""
        return self.head(self.body(y))

    @torch.no_grad()
    def estimate(self, y: torch.Tensor, num_timesteps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """推論用: (時刻 t̂（整数、形状 (B,)）, 雑音の標準偏差 σ̂（[-1,1] 尺度、形状 (B,)）)。"""
        out = self(y)
        t = (out[:, 0].clamp(0, 1) * (num_timesteps - 1)).round().long()
        return t, out[:, 1].clamp(min=0) * NOISE_SCALE

    @torch.no_grad()
    def estimate_motion(
        self, y: torch.Tensor, num_timesteps: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """動きボケ用（out_dim=4）: (時刻 t̂, 雑音の標準偏差 σ̂, 向き θ̂（0〜π のラジアン）)。"""
        out = self(y)
        t = (out[:, 0].clamp(0, 1) * (num_timesteps - 1)).round().long()
        theta = torch.remainder(torch.atan2(out[:, 3], out[:, 2]) / 2.0, torch.pi)
        return t, out[:, 1].clamp(min=0) * NOISE_SCALE, theta
