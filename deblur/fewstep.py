"""少ステップの画像から画像への復元の比較手法（査読者 2 の A3・査読者 3 の M2、2026-11-27）。

どちらも、予測ネットワークは提案手法の時刻条件付き NAFNet と同じ構成（deblur.models の indi_nafnet・rddm_nafnet）で、
学習データ・ボケと雑音の与え方（deblur.train_supervised の劣化）・最適化も提案手法と同じにする。

InDI（Delbracio & Milanfar, TMLR 2023, "Inversion by Direct Iteration"）:
- 劣化画像 y と鮮明な画像 x を直線でつなぐ: x_t = (1 − t)·x + t·y（t ∈ [0, 1]、t = 1 が劣化画像）。
- 学習: F(x_t, t) が x を予測するように L1 を最小にする（t は一様）。
- 推論: x_1 = y から、t を S 段で 0 まで下げる。x_{t−δ} = (δ / t)·F(x_t, t) + (1 − δ / t)·x_t（最後の段は x̂ そのもの）。
  決定論的（雑音を足さない版）。ネットワークには t·(TIME_SCALE) を時刻として渡す。

RDDM（Liu et al., CVPR 2024, "Residual Denoising Diffusion Models"）:
- 残差 I_res = y − x と雑音 ε を別々に拡散させる: x_t = x + ᾱ_t·I_res + β̄_t·ε（t = 1, …, T）。
  α_t は一様（ᾱ_t = t / T）、β_t² は線形に増える（β̄_T = 1）。x_T = y + ε。
- 学習: 入力 [x_t, y] から [I_res, ε] の 2 チャネルを予測し、両方の L1 の和を最小にする。
- 推論: x_T = y + ε から、DDIM と同じ決定論的な更新（η = 0）で S 段: x̂ = x_t − ᾱ_t Î_res − β̄_t ε̂ を [-1, 1] に切り詰め、
  x_s = x̂ + ᾱ_s Î_res + β̄_s ε̂。最初の ε の乱数は generator で固定する。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TIME_SCALE = 999.0  # InDI の連続時刻 t ∈ [0, 1] をネットワークの時刻の埋め込みに渡すときの倍率


# ---------------------------------------------------------------- InDI
def indi_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    t = torch.rand(x.shape[0], device=x.device)
    tt = t.view(-1, 1, 1, 1)
    xt = (1 - tt) * x + tt * y
    return F.l1_loss(model(xt, t * TIME_SCALE), x)


@torch.no_grad()
def indi_sample(model: nn.Module, y: torch.Tensor, steps: int) -> torch.Tensor:
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()
    x = y
    for k in range(steps):
        t, s = ts[k], ts[k + 1]
        xh = model(x, torch.full((y.shape[0],), t * TIME_SCALE, device=y.device)).clamp(-1, 1)
        r = (t - s) / t
        x = r * xh + (1 - r) * x
    return x.clamp(-1, 1)


# ---------------------------------------------------------------- RDDM
class RDDM:
    def __init__(self, num_timesteps: int = 1000, device: torch.device | str = "cpu") -> None:
        T = num_timesteps
        self.num_timesteps = T
        alphas = torch.full((T,), 1.0 / T, dtype=torch.float64)
        betas2 = torch.linspace(1.0, T, T, dtype=torch.float64)
        betas2 = betas2 / betas2.sum()
        # 添字 0 は t = 1。ᾱ・β̄ の先頭に t = 0 の 0 を足し、t = 0, …, T で引けるようにする
        self.abar = (
            torch.cat([torch.zeros(1, dtype=torch.float64), alphas.cumsum(0)]).float().to(device)
        )
        self.bbar = (
            torch.cat([torch.zeros(1, dtype=torch.float64), betas2.cumsum(0).sqrt()])
            .float()
            .to(device)
        )

    def _v(self, a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return a[t].view(-1, 1, 1, 1)

    def loss(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t = torch.randint(1, self.num_timesteps + 1, (x.shape[0],), device=x.device)
        eps = torch.randn_like(x)
        res = y - x
        xt = x + self._v(self.abar, t) * res + self._v(self.bbar, t) * eps
        out = model(torch.cat([xt, y], dim=1), t.float())
        c = x.shape[
            1
        ]  # 出力は [残差（c チャネル）, ε（c チャネル）]（2026-11-30 にカラーへ対応。1 チャネルの計算は同じ）
        return F.l1_loss(out[:, :c], res) + F.l1_loss(out[:, c : 2 * c], eps)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        y: torch.Tensor,
        steps: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        ts = torch.linspace(self.num_timesteps, 0, steps + 1).round().long().tolist()
        eps0 = torch.randn(y.shape, generator=generator, device="cpu").to(y.device)
        x = y + self.bbar[-1] * eps0
        xh = x
        for k in range(steps):
            t = torch.full((y.shape[0],), ts[k], dtype=torch.long, device=y.device)
            out = model(torch.cat([x, y], dim=1), t.float())
            c = y.shape[1]
            res, eps = out[:, :c], out[:, c : 2 * c]
            xh = (x - self._v(self.abar, t) * res - self._v(self.bbar, t) * eps).clamp(-1, 1)
            if ts[k + 1] == 0:
                break
            s = torch.full_like(t, ts[k + 1])
            # 切り詰めた x̂ に合わせて ε を直す（DDIM の慣例）
            eps = (x - xh - self._v(self.abar, t) * res) / self._v(self.bbar, t)
            x = xh + self._v(self.abar, s) * res + self._v(self.bbar, s) * eps
        return xh
