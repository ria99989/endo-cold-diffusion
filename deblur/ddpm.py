"""ボケ画像を条件にした DDPM（比較手法、2026-10-16）。

雑音から画像を作る通常の拡散モデル（Ho et al. 2020、条件付けは SR3: Saharia et al. 2022 と同じく入力に連結）。
提案手法（ボケの拡散、deblur.diffusion）との違いを「拡散のさせ方」だけにするため、予測ネットワークは
時刻条件付き NAFNet と同じ構成（入力 [x_t, y] の 2 チャネル、出力は雑音 ε、deblur.models の cond_ddpm_nafnet）とし、
学習データ・ボケと雑音の与え方・最適化も提案手法と同じにする。

- 順過程: x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε、β は ddpm_beta_start〜ddpm_beta_end の線形（T = ddpm_timesteps）。
- 学習: 損失 ‖ε_θ([x_t, y], t) − ε‖²。y は提案手法の学習と同じ劣化（σ_s のボケ、s は一様、雑音は U(0, 0.05)）。
- 推論: DDIM（Song et al. 2021、η=0）で S ステップ。各ステップで x̂_0 を [-1, 1] に切り詰める。
  初期値 x_T の乱数は generator で固定する。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalDDPM:
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_timesteps = num_timesteps
        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0).float().to(device)

    def _ab(self, t: torch.Tensor) -> torch.Tensor:
        return self.alpha_bar[t].view(-1, 1, 1, 1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        ab = self._ab(t)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps

    def p_losses(self, model: nn.Module, x0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """ボケ画像 y を条件に、雑音 ε の予測の MSE を返す。"""
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        xt = self.q_sample(x0, t, eps)
        return F.mse_loss(model(torch.cat([xt, y], dim=1), t), eps)

    def ddim_timesteps(self, steps: int) -> list[int]:
        """T−1 から 0 までを等間隔に steps 個（大きい順）。"""
        ts = torch.linspace(self.num_timesteps - 1, 0, steps).round().long().tolist()
        return list(dict.fromkeys(ts))

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        y: torch.Tensor,
        steps: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """DDIM（η=0）で y から復元画像（[-1, 1]）を作る。"""
        x = torch.randn(y.shape, generator=generator, device="cpu").to(y.device)
        ts = self.ddim_timesteps(steps)
        x0 = x
        for i, t_idx in enumerate(ts):
            t = torch.full((y.shape[0],), t_idx, dtype=torch.long, device=y.device)
            ab = self._ab(t)
            eps = model(torch.cat([x, y], dim=1), t)
            x0 = ((x - (1.0 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.0, 1.0)
            if i == len(ts) - 1:
                break
            ab_prev = self._ab(torch.full_like(t, ts[i + 1]))
            eps = (x - ab.sqrt() * x0) / (1.0 - ab).sqrt()  # 切り詰めた x̂_0 に合わせた ε
            x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
        return x0
