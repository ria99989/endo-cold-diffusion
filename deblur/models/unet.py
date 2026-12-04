"""時刻条件付き U-Net（Cold Diffusion 用）。

M1/ablation_study/RL_DC_ab.py の定義をそのまま移植したもの。
既存の checkpoints_transu-net/*.pt を strict=True で読み込めるよう、
モジュール名・層構成は変更しないこと。

構造の改善のための選択肢（2026-10-08。既定値は元の構造と同一で、既存の重みもそのまま読める）:
  - global_residual: 出力を「入力＋ネットワークの出力」にする（NAFNet・Restormer と同じ）
  - skip_from: "input"（元。各エンコーダ段の入力をスキップ結合に渡す）/ "output"（各段の縮小前の出力を渡す。通常の U-Net）
  - norm: "group"（元。GroupNorm）/ "layer"（各画素でチャネル方向に正規化。NAFNet と同じ）
  - time_cond: "add"（元。時刻の埋め込みを足す）/ "film"（正規化の後に拡大率とずらし量を掛ける。0 で初期化）
  - attn_down・attn_up: 段ごとに自己注意を使うか（元は全て使う。全解像度 100×100 の自己注意も含む）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_time_embedding(time_steps: torch.Tensor, t_emb_dim: int) -> torch.Tensor:
    """時刻ステップを正弦波埋め込みに変換する。

    Args:
        time_steps: 形状 (B,) の整数時刻。
        t_emb_dim: 埋め込み次元（偶数）。

    Returns:
        形状 (B, t_emb_dim) の埋め込み。
    """
    assert t_emb_dim % 2 == 0, "time embedding must be divisible by 2."
    factor = (
        2
        * torch.arange(start=0, end=t_emb_dim // 2, dtype=torch.float32, device=time_steps.device)
        / t_emb_dim
    )
    factor = 10000**factor
    t_emb = time_steps[:, None] / factor
    return torch.cat([torch.sin(t_emb), torch.cos(t_emb)], dim=1)


class LayerNorm2d(nn.Module):
    """チャネル方向の LayerNorm（各画素で正規化。画像全体の統計を使わない）。"""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)


def make_norm(kind: str, channels: int, num_groups: int = 8) -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(num_groups, channels)
    if kind == "layer":
        return LayerNorm2d(channels)
    raise ValueError(f"未知の norm: {kind}")


class NormActConv(nn.Module):
    """GroupNorm → SiLU → Conv2d のブロック。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int = 8,
        kernel_size: int = 3,
        norm: bool = True,
        act: bool = True,
        dilation: int = 1,
        norm_kind: str = "group",
    ) -> None:
        super().__init__()
        self.g_norm = make_norm(norm_kind, in_channels, num_groups) if norm else nn.Identity()
        self.act = nn.SiLU() if act else nn.Identity()
        pad = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=pad, dilation=dilation
        )

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        """film: 形状 (B, 2C, 1, 1) の [拡大率, ずらし量]。正規化の後に掛ける（AdaGN）。"""
        h = self.g_norm(x)
        if film is not None:
            scale, shift = film.chunk(2, dim=1)
            h = h * (1 + scale) + shift
        return self.conv(self.act(h))


class TimeEmbedding(nn.Module):
    """時刻埋め込みをチャネル数に射影する。"""

    def __init__(self, n_out: int, t_emb_dim: int = 128, film: bool = False) -> None:
        super().__init__()
        self.te_block = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, 2 * n_out if film else n_out))
        if film:
            nn.init.zeros_(self.te_block[1].weight)
            nn.init.zeros_(self.te_block[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.te_block(x)


class SelfAttentionBlock(nn.Module):
    """空間方向のマルチヘッド自己注意。"""

    def __init__(
        self,
        num_channels: int,
        num_groups: int = 8,
        num_heads: int = 4,
        norm: bool = True,
        norm_kind: str = "group",
    ) -> None:
        super().__init__()
        self.norm_kind = norm_kind
        self.g_norm = make_norm(norm_kind, num_channels, num_groups) if norm else nn.Identity()
        self.attn = nn.MultiheadAttention(num_channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, h, w = x.shape
        if self.norm_kind == "layer":
            x = self.g_norm(x)
        x = x.reshape(batch_size, channels, h * w)
        if self.norm_kind == "group":
            x = self.g_norm(x)
        x = x.transpose(1, 2)
        # need_weights=False で注意の重み行列（HW×HW）を返さない高速な実装（SDPA）が使われる
        x, _ = self.attn(x, x, x, need_weights=False)
        return x.transpose(1, 2).reshape(batch_size, channels, h, w)


class Downsample(nn.Module):
    """ストライド畳み込みと MaxPool を連結するダウンサンプル。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int = 2,
        use_conv: bool = True,
        use_mpool: bool = True,
    ) -> None:
        super().__init__()
        self.use_conv = use_conv
        self.use_mpool = use_mpool
        self.cv = (
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=1),
                nn.Conv2d(
                    in_channels,
                    out_channels // 2 if use_mpool else out_channels,
                    kernel_size=4,
                    stride=k,
                    padding=1,
                ),
            )
            if use_conv
            else nn.Identity()
        )
        self.mpool = (
            nn.Sequential(
                nn.MaxPool2d(k, k),
                nn.Conv2d(
                    in_channels,
                    out_channels // 2 if use_conv else out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                ),
            )
            if use_mpool
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_conv:
            return self.mpool(x)
        if not self.use_mpool:
            return self.cv(x)
        return torch.cat([self.cv(x), self.mpool(x)], dim=1)


class Upsample(nn.Module):
    """転置畳み込みとバイリニア補間を連結するアップサンプル。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int = 2,
        use_conv: bool = True,
        use_upsample: bool = True,
    ) -> None:
        super().__init__()
        self.use_conv = use_conv
        self.use_upsample = use_upsample
        half = out_channels // 2 if use_upsample else out_channels
        self.cv = (
            nn.Sequential(
                nn.ConvTranspose2d(in_channels, half, kernel_size=4, stride=k, padding=1),
                nn.Conv2d(half, half, kernel_size=1, stride=1, padding=0),
            )
            if use_conv
            else nn.Identity()
        )
        self.up = (
            nn.Sequential(
                nn.Upsample(scale_factor=k, mode="bilinear", align_corners=False),
                nn.Conv2d(
                    in_channels,
                    out_channels // 2 if use_conv else out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                ),
            )
            if use_upsample
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_conv:
            return self.up(x)
        if not self.use_upsample:
            return self.cv(x)
        return torch.cat([self.cv(x), self.up(x)], dim=1)


class _Stage(nn.Module):
    """残差畳み込み層（＋自己注意）の列。DownC・MidC・UpC の共通部分。"""

    def _build_layers(
        self,
        in_channels: int,
        out_channels: int,
        t_emb_dim: int,
        n: int,
        dilations: list[int],
        attn: bool,
        norm: str,
        film: bool,
    ) -> None:
        self.num_layers_total = n
        self.film = film
        self.use_attn = attn
        self.conv1 = nn.ModuleList(
            [
                NormActConv(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    dilation=dilations[i],
                    norm_kind=norm,
                )
                for i in range(n)
            ]
        )
        self.conv2 = nn.ModuleList(
            [
                NormActConv(out_channels, out_channels, dilation=dilations[i], norm_kind=norm)
                for i in range(n)
            ]
        )
        self.te_block = nn.ModuleList(
            [TimeEmbedding(out_channels, t_emb_dim, film) for _ in range(n)]
        )
        if attn:
            self.attn_block = nn.ModuleList(
                [SelfAttentionBlock(out_channels, norm_kind=norm) for _ in range(n)]
            )
        self.res_block = nn.ModuleList(
            [
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=1)
                for i in range(n)
            ]
        )

    def _layers(self, out: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_layers_total):
            resnet_input = out
            out = self.conv1[i](out)
            te = self.te_block[i](t_emb)[:, :, None, None]
            if self.film:
                out = self.conv2[i](out, film=te)
            else:
                out = self.conv2[i](out + te)
            out = out + self.res_block[i](resnet_input)
            if self.use_attn:
                out = out + self.attn_block[i](out)
        return out


class DownC(_Stage):
    """エンコーダ段（残差畳み込み＋自己注意＋ダウンサンプル）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        t_emb_dim: int = 128,
        num_layers: int = 2,
        down_sample: bool = True,
        attn: bool = True,
        norm: str = "group",
        film: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self._build_layers(
            in_channels, out_channels, t_emb_dim, num_layers, [1] * num_layers, attn, norm, film
        )
        self.down_block = Downsample(out_channels, out_channels) if down_sample else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, return_pre: bool = False):
        """return_pre=True なら（縮小前の出力, 縮小後の出力）を返す。"""
        out = self._layers(x, t_emb)
        if return_pre:
            return out, self.down_block(out)
        return self.down_block(out)


class MidC(_Stage):
    """ボトルネック段（膨張畳み込みの残差ブロック）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        t_emb_dim: int = 128,
        num_layers: int = 3,
        norm: str = "group",
        film: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        dilations = [2**i for i in range(num_layers + 1)]
        self._build_layers(
            in_channels, out_channels, t_emb_dim, num_layers + 1, dilations, False, norm, film
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return self._layers(x, t_emb)


class UpC(_Stage):
    """デコーダ段（アップサンプル＋スキップ結合＋残差畳み込み＋自己注意）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        t_emb_dim: int = 128,
        num_layers: int = 2,
        up_sample: bool = True,
        attn: bool = True,
        norm: str = "group",
        film: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self._build_layers(
            in_channels, out_channels, t_emb_dim, num_layers, [1] * num_layers, attn, norm, film
        )
        self.up_block = Upsample(in_channels, in_channels // 2) if up_sample else nn.Identity()

    def forward(self, x: torch.Tensor, down_out: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.up_block(x)
        if x.shape[2:] != down_out.shape[2:]:
            x = F.interpolate(x, size=down_out.shape[2:], mode="bilinear", align_corners=False)
        return self._layers(torch.cat([x, down_out], dim=1), t_emb)


class Unet(nn.Module):
    """時刻 t のボケ画像から x0（鮮明画像）を予測する U-Net。"""

    def __init__(
        self,
        im_channels: int = 1,
        down_ch: tuple[int, ...] = (32, 64, 128, 256),
        mid_ch: tuple[int, ...] = (256, 256, 128),
        up_ch: tuple[int, ...] = (256, 128, 64, 16),
        down_sample: tuple[bool, ...] = (True, True, False),
        t_emb_dim: int = 128,
        num_downc_layers: int = 2,
        num_midc_layers: int = 2,
        num_upc_layers: int = 2,
        global_residual: bool = False,
        skip_from: str = "input",
        norm: str = "group",
        time_cond: str = "add",
        attn_down: tuple[bool, ...] = (True, True, True),
        attn_up: tuple[bool, ...] = (True, True, True),
    ) -> None:
        super().__init__()
        self.im_channels = im_channels
        self.t_emb_dim = t_emb_dim
        self.global_residual = global_residual
        if skip_from not in ("input", "output"):
            raise ValueError(f"未知の skip_from: {skip_from}")
        self.skip_from = skip_from
        film = {"add": False, "film": True}[time_cond]
        up_sample = list(reversed(down_sample))

        self.cv1 = nn.Conv2d(im_channels, down_ch[0], kernel_size=3, padding=1)
        self.t_proj = nn.Sequential(
            nn.Linear(t_emb_dim, t_emb_dim), nn.SiLU(), nn.Linear(t_emb_dim, t_emb_dim)
        )
        self.downs = nn.ModuleList(
            [
                DownC(
                    down_ch[i],
                    down_ch[i + 1],
                    t_emb_dim,
                    num_downc_layers,
                    down_sample[i],
                    attn=attn_down[i],
                    norm=norm,
                    film=film,
                )
                for i in range(len(down_ch) - 1)
            ]
        )
        self.mids = nn.ModuleList(
            [
                MidC(mid_ch[i], mid_ch[i + 1], t_emb_dim, num_midc_layers, norm=norm, film=film)
                for i in range(len(mid_ch) - 1)
            ]
        )
        self.ups = nn.ModuleList(
            [
                UpC(
                    up_ch[i],
                    up_ch[i + 1],
                    t_emb_dim,
                    num_upc_layers,
                    up_sample[i],
                    attn=attn_up[i],
                    norm=norm,
                    film=film,
                )
                for i in range(len(up_ch) - 1)
            ]
        )
        if skip_from == "output":
            # 各段の縮小前の出力（down_ch[i+1] チャネル）を、元のスキップ結合と同じチャネル数（down_ch[i]）に揃える
            self.skip_proj = nn.ModuleList(
                [
                    nn.Conv2d(down_ch[i + 1], down_ch[i], kernel_size=1)
                    for i in range(len(down_ch) - 1)
                ]
            )
        self.cv2 = nn.Sequential(
            make_norm(norm, up_ch[-1]),
            nn.Conv2d(up_ch[-1], im_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.cv1(x)
        t_emb = self.t_proj(get_time_embedding(t, self.t_emb_dim))
        down_outs = []
        for i, down in enumerate(self.downs):
            if self.skip_from == "input":
                down_outs.append(out)
                out = down(out, t_emb)
            else:
                pre, out = down(out, t_emb, return_pre=True)
                down_outs.append(self.skip_proj[i](pre))
        for mid in self.mids:
            out = mid(out, t_emb)
        for up in self.ups:
            out = up(out, down_outs.pop(), t_emb)
        out = self.cv2(out)
        return x + out if self.global_residual else out
