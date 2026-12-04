"""Restormer（比較手法）。Zamir et al., "Restormer: Efficient Transformer for High-Resolution Image Restoration",
CVPR 2022 の構成を論文に従って実装したもの。

- 自己注意をチャネル方向で計算する MDTA（Multi-Dconv head Transposed Attention）と、
  ゲート付きの FFN（GDFN）からなる Transformer ブロックを U 字型に並べる。計算量は画素数に比例する。
- 既定値は論文の Restormer（dim 48、ブロック数 [4, 6, 6, 8]、ヘッド数 [1, 2, 4, 8]、FFN の拡大率 2.66、refinement 4）。
- 入力は 1 チャネル（グレースケール、[-1, 1]）。出力は入力＋残差。画像の大きさは 8 の倍数に反射パディングして処理する。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """チャネル方向の LayerNorm（バイアスあり）。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).reshape(b, c, h, w)


class GDFN(nn.Module):
    def __init__(self, dim: int, expansion: float) -> None:
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class MDTA(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.heads, c // self.heads, h * w) for t in (q, k, v))
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        out = attn.softmax(dim=-1) @ v
        return self.project_out(out.reshape(b, c, h, w))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, expansion: float) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = MDTA(dim, heads)
        self.norm2 = LayerNorm(dim)
        self.ffn = GDFN(dim, expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


def _stage(dim: int, n: int, heads: int, expansion: float) -> nn.Sequential:
    return nn.Sequential(*[TransformerBlock(dim, heads, expansion) for _ in range(n)])


class Restormer(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        dim: int = 48,
        blocks: tuple[int, int, int, int] = (4, 6, 6, 8),
        refinement: int = 4,
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        expansion: float = 2.66,
    ) -> None:
        super().__init__()
        self.embed = nn.Conv2d(in_channels, dim, 3, padding=1, bias=False)
        self.enc1 = _stage(dim, blocks[0], heads[0], expansion)
        self.down12 = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2)
        )
        self.enc2 = _stage(dim * 2, blocks[1], heads[1], expansion)
        self.down23 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1, bias=False), nn.PixelUnshuffle(2)
        )
        self.enc3 = _stage(dim * 4, blocks[2], heads[2], expansion)
        self.down34 = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2)
        )
        self.latent = _stage(dim * 8, blocks[3], heads[3], expansion)
        self.up43 = nn.Sequential(
            nn.Conv2d(dim * 8, dim * 16, 3, padding=1, bias=False), nn.PixelShuffle(2)
        )
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.dec3 = _stage(dim * 4, blocks[2], heads[2], expansion)
        self.up32 = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 8, 3, padding=1, bias=False), nn.PixelShuffle(2)
        )
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.dec2 = _stage(dim * 2, blocks[1], heads[1], expansion)
        self.up21 = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, 3, padding=1, bias=False), nn.PixelShuffle(2)
        )
        self.dec1 = _stage(dim * 2, blocks[0], heads[0], expansion)
        self.refine = _stage(dim * 2, refinement, heads[0], expansion)
        self.output = nn.Conv2d(dim * 2, in_channels, 3, padding=1, bias=False)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        h, w = inp.shape[-2:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        x0 = F.pad(inp, (0, pw, 0, ph), mode="reflect")
        e1 = self.enc1(self.embed(x0))
        e2 = self.enc2(self.down12(e1))
        e3 = self.enc3(self.down23(e2))
        lat = self.latent(self.down34(e3))
        d3 = self.dec3(self.reduce3(torch.cat([self.up43(lat), e3], 1)))
        d2 = self.dec2(self.reduce2(torch.cat([self.up32(d3), e2], 1)))
        d1 = self.dec1(torch.cat([self.up21(d2), e1], 1))
        out = self.output(self.refine(d1)) + x0
        return out[..., :h, :w]
