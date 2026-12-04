"""Cold Diffusion（ガウシアンボケを劣化過程とする拡散）と Richardson–Lucy 補正。

M1/DLHacks/trans_u-net.py（学習。checkpoints_transu-net を作ったスクリプト）と
M1/ablation_study/RL_DC_ab.py（推論）の BlurringDiffusion を統合したもの。
既定値では数値処理は元実装と同一（カーネルサイズ 101、reflect パディング、動的クリッピング q=0.99、
損失 L1 + 0.05·TV、学習ノイズ 0.05·t/T、Cold Diffusion の improved sampling）。
画像は [-1, 1] に正規化されている前提。

追加した選択肢（2026-10-03、results/debug_noise_2026-10-03.md を参照）:
  - sampler="naive": x_{t-1} = D(x̂0, t-1)。入力のノイズを次のステップへ引き継がない
  - train_noise_mode="uniform": 全ての t で σ_n ~ U(0, train_noise_level) のノイズを加えて学習する（ノイズ耐性）
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

Sampler = Literal["improved", "naive"]
NoiseMode = Literal["scaled_t", "uniform"]
LossType = Literal["l1_tv", "mse"]


class BlurringDiffusion:
    """時刻 t に応じた σ のガウシアンボケで劣化させる決定的拡散過程。"""

    def __init__(
        self,
        sigma_start: float,
        sigma_end: float,
        num_timesteps: int,
        kernel_size: int = 101,
        train_noise_level: float = 0.05,
        train_noise_mode: NoiseMode = "scaled_t",
        loss_type: LossType = "l1_tv",
        tv_weight: float = 0.05,
        separable: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        """
        Args:
            sigma_start: t=0 のボケ σ。
            sigma_end: t=T-1 のボケ σ。
            num_timesteps: 拡散ステップ数 T。
            kernel_size: ガウシアンカーネルの一辺（奇数に補正される）。
            train_noise_level: 学習時に注入するノイズの強さ（[-1,1] 尺度の標準偏差）。
            train_noise_mode: "scaled_t" は level·t/T（元実装）、"uniform" は全 t で U(0, level)。
            loss_type: "l1_tv"（元実装・論文）か "mse"。
            tv_weight: TV 損失の重み。
            separable: True ならガウシアンを縦横の 1 次元畳み込みに分けて計算する。
                2 次元カーネルとの差は浮動小数点の丸め誤差のみ（8bit 画像では最大 1 階調）。
            device: 計算デバイス。
        """
        self.num_timesteps = num_timesteps
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.train_noise_level = train_noise_level
        self.train_noise_mode = train_noise_mode
        self.loss_type = loss_type
        self.tv_weight = tv_weight
        self.separable = separable
        self.device = torch.device(device)
        self.sigmas = torch.linspace(sigma_start, sigma_end, num_timesteps, device=self.device)
        self._kernel_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._kernel1d_cache: dict[int, torch.Tensor] = {}

    def get_gaussian_kernel(self, sigma: torch.Tensor, channels: int = 1) -> torch.Tensor:
        """正規化済みの 2 次元ガウシアンカーネル（形状 (C,1,k,k)）を返す。"""
        k = self.kernel_size
        x_coord = torch.arange(k, device=self.device)
        x_grid = x_coord.repeat(k).view(k, k)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        mean = (k - 1) / 2.0
        variance = sigma**2.0
        kernel = (1.0 / (2.0 * math.pi * variance)) * torch.exp(
            -torch.sum((xy_grid - mean) ** 2.0, dim=-1) / (2 * variance)
        )
        kernel = kernel / torch.sum(kernel)
        return kernel.view(1, 1, k, k).repeat(channels, 1, 1, 1)

    def _kernel(self, time_step: int, channels: int) -> torch.Tensor:
        """時刻ごとのカーネルを一度だけ作って再利用する（値は get_gaussian_kernel と同一）。"""
        key = (time_step, channels)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = self.get_gaussian_kernel(self.sigmas[time_step], channels)
        return self._kernel_cache[key]

    def _kernel1d(self, time_step: int) -> torch.Tensor:
        """2 次元カーネルを縦横に分解した 1 次元カーネル（outer(g, g) が 2 次元カーネルに一致）。"""
        if time_step not in self._kernel1d_cache:
            k = self.kernel_size
            coord = torch.arange(k, device=self.device, dtype=torch.float32) - (k - 1) / 2.0
            g = torch.exp(-(coord**2) / (2 * self.sigmas[time_step] ** 2))
            self._kernel1d_cache[time_step] = g / g.sum()
        return self._kernel1d_cache[time_step]

    def _blur_separable(self, x: torch.Tensor, time_step: int) -> torch.Tensor:
        """reflect パディング後に横・縦の 1 次元畳み込みでぼかす。"""
        c = x.shape[1]
        k = self.kernel_size
        g = self._kernel1d(time_step)
        pad = k // 2
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        x = F.conv2d(x, g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(x, g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)

    def _blur_fast(self, x: torch.Tensor, time_step: int, truncate: float = 4.0) -> torch.Tensor:
        """RL-DC を軽くするためのぼかし（2026-11-30、研究メモ §78）。縦横の 1 次元畳み込みに分け、
        ガウシアンを中心から truncate·σ（最低 1 画素、kernel_size の半分まで）で切って和 1 に正規化し直す。
        reflect パディングは切ったカーネルの半径の分だけ。2 次元カーネル（blur）との差は、切った裾（4σ の外は 6e-5 以下）の分だけ。
        """
        c = x.shape[1]
        sigma = float(self.sigmas[time_step])
        r = min(max(1, math.ceil(truncate * sigma)), self.kernel_size // 2)
        g = self._kernel1d(time_step)
        mid = self.kernel_size // 2
        g = g[mid - r : mid + r + 1]
        g = g / g.sum()
        k = 2 * r + 1
        x = F.pad(x, (r, r, r, r), mode="reflect")
        x = F.conv2d(x, g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(x, g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)

    def blur(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """バッチの各画像を、その時刻 t の σ でぼかす。"""
        x_blurred = torch.zeros_like(x)
        padding = self.kernel_size // 2
        for time_step in torch.unique(t).tolist():
            mask = t == time_step
            if self.sigmas[time_step] < 1e-5:
                x_blurred[mask] = x[mask]
                continue
            if self.separable:
                x_blurred[mask] = self._blur_separable(x[mask], time_step)
                continue
            kernel = self._kernel(time_step, x.shape[1])
            sub_x = F.pad(x[mask], (padding, padding, padding, padding), mode="reflect")
            x_blurred[mask] = F.conv2d(sub_x, kernel, groups=x.shape[1])
        return x_blurred

    def training_noise_std(self, t: torch.Tensor) -> torch.Tensor:
        """学習時に各サンプルへ加えるノイズの標準偏差（形状 (B,1,1,1)）。"""
        if self.train_noise_mode == "scaled_t":
            return self.train_noise_level * t.float().view(-1, 1, 1, 1) / self.num_timesteps
        if self.train_noise_mode == "uniform":
            u = torch.rand(t.shape[0], 1, 1, 1, device=t.device)
            return self.train_noise_level * u
        raise ValueError(f"未知の train_noise_mode: {self.train_noise_mode}")

    def p_losses(self, model: nn.Module, x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """学習損失: ぼかし＋ノイズを与えた入力から x0 を予測し、L1+TV（または MSE）で評価する。"""
        x_blurred = self.blur(x_start, t)
        x_blurred = x_blurred + torch.randn_like(x_blurred) * self.training_noise_std(t)
        pred_x0 = model(x_blurred, t)
        if self.loss_type == "mse":
            return F.mse_loss(pred_x0, x_start)
        l1 = F.l1_loss(pred_x0, x_start)
        tv = torch.mean(torch.abs(pred_x0[:, :, :, :-1] - pred_x0[:, :, :, 1:])) + torch.mean(
            torch.abs(pred_x0[:, :, :-1, :] - pred_x0[:, :, 1:, :])
        )
        return l1 + self.tv_weight * tv

    def apply_richardson_lucy(
        self,
        pred_x0: torch.Tensor,
        x_blurry: torch.Tensor,
        iterations: int,
        alpha: float,
        psf_t: int | None = None,
    ) -> torch.Tensor:
        """予測 x0 を初期値に RL 反復を行い、(1-α)·予測 + α·RL結果 を返す。

        psf_t: PSF として使う時刻（その時刻のガウシアン）。None なら T−1（元実装）。
        """
        eps = 1e-6
        x_k = torch.clamp((pred_x0 + 1.0) / 2.0, min=eps)
        y = torch.clamp((x_blurry + 1.0) / 2.0, min=eps)
        t_psf = self.num_timesteps - 1 if psf_t is None else psf_t
        t_max = torch.full((x_blurry.shape[0],), t_psf, dtype=torch.long, device=self.device)
        for _ in range(iterations):
            blurred_xk = torch.clamp(self.blur(x_k, t_max), min=eps)
            x_k = x_k * self.blur(y / blurred_xk, t_max)
        rl_corrected_x0 = x_k * 2.0 - 1.0
        return (1.0 - alpha) * pred_x0 + alpha * rl_corrected_x0

    def apply_richardson_lucy_fast(
        self,
        pred_x0: torch.Tensor,
        x_blurry: torch.Tensor,
        iterations: int,
        alpha: float,
        psf_t: int,
    ) -> torch.Tensor:
        """apply_richardson_lucy と同じ計算を、軽いぼかし（_blur_fast）で行う（2026-11-30、研究メモ §78）。"""
        eps = 1e-6
        x_k = torch.clamp((pred_x0 + 1.0) / 2.0, min=eps)
        y = torch.clamp((x_blurry + 1.0) / 2.0, min=eps)
        for _ in range(iterations):
            blurred_xk = torch.clamp(self._blur_fast(x_k, psf_t), min=eps)
            x_k = x_k * self._blur_fast(y / blurred_xk, psf_t)
        return (1.0 - alpha) * pred_x0 + alpha * (x_k * 2.0 - 1.0)

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
        original_blurry: torch.Tensor,
        rl_alpha: float,
        rl_iterations: int,
        sampler: Sampler = "improved",
    ) -> torch.Tensor:
        """逆過程の 1 ステップ（Cold Diffusion の更新式＋任意の RL 補正）。

        sampler:
            "improved": x_{t-1} = x_t − D(x̂0, t) + D(x̂0, t−1)（Bansal et al. の Algorithm 2、元実装）。
                        x_t に含まれる入力ノイズは最終ステップまで残る。
            "naive":    x_{t-1} = D(x̂0, t−1)（Algorithm 1）。入力ノイズを引き継がない。
        """
        pred_x0 = model(x, t)

        # 動的クリッピング
        abs_x0 = torch.abs(pred_x0).view(pred_x0.shape[0], -1)
        s = torch.quantile(abs_x0, 0.99, dim=1, keepdim=True)[0]
        s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
        pred_x0 = torch.clamp(pred_x0, -s, s) / s

        if rl_alpha > 0.0:
            pred_x0 = self.apply_richardson_lucy(pred_x0, original_blurry, rl_iterations, rl_alpha)

        if t_index == 0:
            return pred_x0
        t_prev = torch.full_like(t, t_index - 1)
        if sampler == "naive":
            return self.blur(pred_x0, t_prev)
        if sampler == "improved":
            return x - self.blur(pred_x0, t) + self.blur(pred_x0, t_prev)
        raise ValueError(f"未知の sampler: {sampler}")

    @staticmethod
    def step_schedule(
        num_timesteps: int, num_steps: int | None, start_t: int | None = None
    ) -> list[int]:
        """逆過程でたどる時刻番号（降順）。

        start_t（既定 T−1）から 0 まで。num_steps 指定時はその範囲から等間隔に選ぶ（両端を含む）。
        """
        start = num_timesteps - 1 if start_t is None else start_t
        if num_steps is None or num_steps > start:
            return list(range(start, -1, -1))
        values = torch.linspace(start, 0, num_steps).round().long().tolist()
        return sorted(set(values), reverse=True)

    @torch.no_grad()
    def restore(
        self,
        model: nn.Module,
        x_blurry: torch.Tensor,
        rl_alpha: float | Sequence[float] = 0.0,
        rl_iterations: int = 1,
        sampler: Sampler = "improved",
        num_steps: int | None = None,
        carry: float | torch.Tensor | None = None,
        start_t: int | None = None,
        x_init: torch.Tensor | None = None,
        psf_t: int | None = None,
    ) -> torch.Tensor:
        """ボケ画像 x_blurry（[-1,1]）を t=T-1 から t=0 まで逆拡散して復元する。

        Args:
            num_steps: 使うステップ数。None なら全 T ステップ。指定すると T−1..0 から等間隔に選ぶ
                （T=50 で学習したモデルを 5 ステップで推論する、など。時刻の意味は学習と一致したまま）。
            carry: 更新式 x_{t'} = D(x̂0, t') + carry·(x_t − D(x̂0, t)) の係数（t' は次にたどる時刻）。
                1 で sampler="improved"、0 で "naive" と同じ式。0<carry<1 は観測ノイズをステップごとに carry 倍に減衰させる。
                形状 (B,1,1,1) のテンソルなら画像ごとに異なる値を使う（deblur.noise.carry_from_noise）。
                None なら sampler に従う。
            rl_alpha: RL-DC の混合率。ステップごとに変えるときは、たどるステップ数と同じ長さの列を渡す（1 つ目が最初のステップ）。
            start_t: 逆過程を始める時刻（観測のボケの強さに対応する時刻）。None なら T−1。
                指定すると RL-DC の PSF もこの時刻のガウシアンにする（観測のボケと一致させるため）。
            x_init: 逆過程の最初の状態（None なら観測そのもの）。別の手法の出力をぼかしたものから始めるときに使う。
            psf_t: RL-DC の PSF の時刻（None なら start_t、それも None なら T−1）。
                x_init から始めるときは、開始時刻と観測のボケが一致しないので別に指定する。
        """
        if (
            num_steps is None
            and carry is None
            and start_t is None
            and x_init is None
            and not isinstance(rl_alpha, Sequence)
        ):
            # 元実装と同じ計算順序（数値を完全に一致させるため別経路にしている）
            img = x_blurry.to(self.device)
            batch_size = img.shape[0]
            for i in reversed(range(self.num_timesteps)):
                t = torch.full((batch_size,), i, dtype=torch.long, device=self.device)
                img = self.p_sample(model, img, t, i, x_blurry, rl_alpha, rl_iterations, sampler)
            return img

        lam = carry if carry is not None else {"improved": 1.0, "naive": 0.0}[sampler]
        steps = self.step_schedule(self.num_timesteps, num_steps, start_t)
        if isinstance(rl_alpha, Sequence):
            if len(rl_alpha) != len(steps):
                raise ValueError(
                    f"rl_alpha の長さ {len(rl_alpha)} がステップ数 {len(steps)} と違う"
                )
            alphas = [float(a) for a in rl_alpha]
        else:
            alphas = [float(rl_alpha)] * len(steps)
        x_blurry = x_blurry.to(self.device)
        x = x_blurry if x_init is None else x_init.to(self.device)
        rl_psf_t = psf_t if psf_t is not None else start_t
        for k, t_idx in enumerate(steps):
            t = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=self.device)
            pred_x0 = model(x, t)
            abs_x0 = torch.abs(pred_x0).view(pred_x0.shape[0], -1)
            s = torch.quantile(abs_x0, 0.99, dim=1, keepdim=True)[0]
            s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
            pred_x0 = torch.clamp(pred_x0, -s, s) / s
            if alphas[k] > 0.0:
                pred_x0 = self.apply_richardson_lucy(
                    pred_x0, x_blurry, rl_iterations, alphas[k], psf_t=rl_psf_t
                )
            if k == len(steps) - 1:
                return pred_x0
            t_next = torch.full_like(t, steps[k + 1])
            x = self.blur(pred_x0, t_next) + lam * (x - self.blur(pred_x0, t))
        return x


def motion_kernels(
    lengths: torch.Tensor, theta: torch.Tensor, size: int, points: int = 64
) -> torch.Tensor:
    """中心を通る長さ lengths・向き theta の直線の PSF（形状 (B,1,size,size)、和 1）。

    直線上に points 個の点を等間隔に置き、各点を双線形に配る（experiments/2026-10-04_blur_mismatch.py の
    motion_kernel と同じ考え方）。scatter を使わずに距離から重みを計算するので、決定的な計算になる。
    長さ 0 なら中心の 1 画素（ボケなし）。中心について点対称なので、転置（RL の H^T）は同じカーネル。
    """
    c0 = (size - 1) / 2.0
    s = torch.linspace(-0.5, 0.5, points, device=lengths.device)
    off = lengths.view(-1, 1) * s.view(1, -1)  # (B, P)
    px = c0 + off * torch.cos(theta).view(-1, 1)
    py = c0 + off * torch.sin(theta).view(-1, 1)
    grid = torch.arange(size, device=lengths.device, dtype=torch.float32)
    wx = torch.clamp(1.0 - (grid.view(1, 1, -1) - px.unsqueeze(-1)).abs(), min=0.0)  # (B, P, size)
    wy = torch.clamp(1.0 - (grid.view(1, 1, -1) - py.unsqueeze(-1)).abs(), min=0.0)
    k = torch.einsum("bpy,bpx->byx", wy, wx)
    k = k / k.sum(dim=(1, 2), keepdim=True)
    return k.unsqueeze(1)


class MotionDiffusion(BlurringDiffusion):
    """時刻 t に応じた長さ ℓ_t = motion_max_len·t/(T−1) の直線の動きボケで劣化させる決定的拡散過程（2026-10-11）。

    向き θ は画像ごとに決まり、時刻によらない（同じ向きに長さだけが伸びる。露光時間を延ばしたのと同じ）。
    blur(x, t) は self.theta（形状 (B,)）の向きを使う。学習では p_losses が毎回一様乱数で決め、
    推論では推定した向きを set_theta で与える。BlurringDiffusion の逆過程・RL 補正はそのまま使える。
    self.sigmas は互換のため長さ（画素）を入れておく（ガウシアンの σ ではない）。
    """

    def __init__(
        self,
        max_len: float,
        num_timesteps: int,
        kernel_size: int = 31,
        train_noise_level: float = 0.05,
        train_noise_mode: NoiseMode = "uniform",
        loss_type: LossType = "l1_tv",
        tv_weight: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(
            0.0,
            max_len,
            num_timesteps,
            kernel_size=kernel_size,
            train_noise_level=train_noise_level,
            train_noise_mode=train_noise_mode,
            loss_type=loss_type,
            tv_weight=tv_weight,
            device=device,
        )
        self.lengths = self.sigmas
        self.theta: torch.Tensor | None = None

    def set_theta(self, theta: torch.Tensor | float, batch: int = 1) -> None:
        if not torch.is_tensor(theta):
            theta = torch.full((batch,), float(theta))
        self.theta = theta.to(self.device, torch.float32).view(-1)

    def sample_theta(self, batch: int) -> torch.Tensor:
        self.theta = torch.rand(batch, device=self.device) * math.pi
        return self.theta

    def blur(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """バッチの各画像を、時刻 t の長さ・self.theta の向きの直線でぼかす（reflect パディング）。"""
        b, c, h, w = x.shape
        if self.theta is None or self.theta.numel() != b:
            raise ValueError("MotionDiffusion: set_theta で画像の枚数分の向きを与えてください")
        k = motion_kernels(self.lengths[t].float(), self.theta, self.kernel_size)  # (B,1,K,K)
        p = self.kernel_size // 2
        xp = F.pad(x, (p, p, p, p), mode="reflect").reshape(1, b * c, h + 2 * p, w + 2 * p)
        out = F.conv2d(xp, k.repeat_interleave(c, dim=0), groups=b * c)
        return out.view(b, c, h, w)

    def p_losses(self, model: nn.Module, x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.sample_theta(x_start.shape[0])
        return super().p_losses(model, x_start, t)


class MixedDiffusion(BlurringDiffusion):
    """画像ごとに、等方ガウシアン（σ_t）か直線の動きボケ（長さ ℓ_t・向き θ）のどちらかで劣化させる決定的拡散過程（2026-11-29）。

    両方の種類のボケを 1 つの予測ネットワークに学習させるため（研究メモ §75）。時刻 t は、ガウシアンなら σ_t（sigma_start〜sigma_end）、
    動きボケなら ℓ_t = max_len·t/(T−1) を表す。ネットワークには種類を与えない（画像から読み取る）。
    学習では p_losses が画像ごとに種類（動きボケの割合 p_motion）と向きを一様乱数で決める。推論では set_kind で種類と向きを与える。
    """

    def __init__(
        self,
        sigma_start: float,
        sigma_end: float,
        max_len: float,
        num_timesteps: int,
        kernel_size: int = 101,
        motion_kernel_size: int = 31,
        p_motion: float = 0.5,
        train_noise_level: float = 0.05,
        train_noise_mode: NoiseMode = "uniform",
        loss_type: LossType = "l1_tv",
        tv_weight: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(
            sigma_start,
            sigma_end,
            num_timesteps,
            kernel_size=kernel_size,
            train_noise_level=train_noise_level,
            train_noise_mode=train_noise_mode,
            loss_type=loss_type,
            tv_weight=tv_weight,
            device=device,
        )
        self.motion = MotionDiffusion(
            max_len, num_timesteps, kernel_size=motion_kernel_size, device=device
        )
        self.p_motion = p_motion
        self.is_motion: torch.Tensor | None = None
        self.theta: torch.Tensor | None = None

    def set_kind(
        self, is_motion: torch.Tensor | bool, theta: torch.Tensor | float = 0.0, batch: int = 1
    ) -> None:
        if not torch.is_tensor(is_motion):
            is_motion = torch.full((batch,), bool(is_motion))
        if not torch.is_tensor(theta):
            theta = torch.full((is_motion.numel(),), float(theta))
        self.is_motion = is_motion.to(self.device).view(-1).bool()
        self.theta = theta.to(self.device, torch.float32).view(-1)

    def blur(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.is_motion is None or not bool(self.is_motion.any()):
            return super().blur(x, t)
        m = self.is_motion
        out = torch.empty_like(x)
        if bool((~m).any()):
            out[~m] = super().blur(x[~m], t[~m])
        self.motion.set_theta(self.theta[m])
        out[m] = self.motion.blur(x[m], t[m])
        return out

    def p_losses(self, model: nn.Module, x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b = x_start.shape[0]
        self.set_kind(
            torch.rand(b, device=self.device) < self.p_motion,
            torch.rand(b, device=self.device) * math.pi,
        )
        return super().p_losses(model, x_start, t)


def build_diffusion(dc, device: torch.device | str) -> BlurringDiffusion:
    """設定（DiffusionConfig）から劣化過程を作る。"""
    if dc.kind == "motion":
        return MotionDiffusion(
            dc.motion_max_len,
            dc.num_timesteps,
            kernel_size=dc.motion_kernel_size,
            train_noise_level=dc.train_noise_level,
            train_noise_mode=dc.train_noise_mode,
            loss_type=dc.loss_type,
            tv_weight=dc.tv_weight,
            device=device,
        )
    if dc.kind == "mixed":
        return MixedDiffusion(
            dc.sigma_start,
            dc.sigma_end,
            dc.motion_max_len,
            dc.num_timesteps,
            kernel_size=dc.kernel_size,
            motion_kernel_size=dc.motion_kernel_size,
            train_noise_level=dc.train_noise_level,
            train_noise_mode=dc.train_noise_mode,
            loss_type=dc.loss_type,
            tv_weight=dc.tv_weight,
            device=device,
        )
    if dc.kind != "gaussian":
        raise ValueError(f"未知の diffusion.kind: {dc.kind}")
    return BlurringDiffusion(
        dc.sigma_start,
        dc.sigma_end,
        dc.num_timesteps,
        kernel_size=dc.kernel_size,
        train_noise_level=dc.train_noise_level,
        train_noise_mode=dc.train_noise_mode,
        loss_type=dc.loss_type,
        tv_weight=dc.tv_weight,
        device=device,
    )
