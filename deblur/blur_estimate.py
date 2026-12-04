"""観測画像のボケの強さに対応する時刻 t̂ の推定（学習不要）。

Cold Diffusion では時刻 t とボケの強さ σ_t が 1 対 1 に対応するので、予測 x̂0 をぼかしたものが観測 y と最も一致する t を探す。
予測 x̂0 = R(y, t) 自体も t に依存するため、予測と t の推定を交互に繰り返す（t の初期値は T−1）。
繰り返し回数 3 は val で選んだ値（results/psf_estimator_2026-10-04.md の E3-3、平均絶対誤差 0.129）。
experiments/2026-10-04_blind_psf.py の E3 と同じ計算。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from deblur.diffusion import BlurringDiffusion


def predict_clipped(model: nn.Module, y: torch.Tensor, t: int) -> torch.Tensor:
    """時刻 t として x̂0 を予測する（動的クリッピング付き。逆過程と同じ処理）。"""
    p = model(y, torch.full((y.shape[0],), t, dtype=torch.long, device=y.device))
    s = torch.quantile(p.abs().view(p.shape[0], -1), 0.99, dim=1, keepdim=True)
    s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
    return torch.clamp(p, -s, s) / s


@torch.no_grad()
def estimate_start_t(
    model: nn.Module,
    diffusion: BlurringDiffusion,
    y: torch.Tensor,
    rounds: int = 3,
    calibration: tuple[float, float] | None = None,
) -> int:
    """1 枚の観測 y（形状 (1,1,H,W)、[-1,1]）のボケに対応する時刻 t̂ を返す。

    Args:
        rounds: 予測と t の推定を交互に繰り返す回数（ネットワークの評価回数）。
        calibration: (a, b) を与えると、推定した σ̂ を a·σ̂ + b に補正してから時刻に戻す
            （繰り返しを減らしたときの偏りの補正。係数は val で最小二乗により求める）。
    """
    num_t = diffusion.num_timesteps
    t = num_t - 1
    for _ in range(rounds):
        x0 = predict_clipped(model, y, t)
        errs = torch.stack(
            [
                ((diffusion.blur(x0, torch.tensor([k], device=y.device)) - y) ** 2).mean()
                for k in range(num_t)
            ]
        )
        t = int(torch.argmin(errs).item())
    if calibration is not None:
        a, b = calibration
        sigma = a * float(diffusion.sigmas[t]) + b
        t = int(torch.argmin((diffusion.sigmas - sigma).abs()).item())
    return t
