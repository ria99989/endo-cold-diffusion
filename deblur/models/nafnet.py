"""NAFNet（比較手法）。Chen et al., "Simple Baselines for Image Restoration", ECCV 2022 の構成を論文に従って実装したもの。

- 非線形の活性化関数を使わず、SimpleGate（チャネルを 2 分割して掛け合わせる）と
  Simplified Channel Attention で構成したブロック（NAFBlock）を U 字型に並べる。
- 既定値は GoPro 用の NAFNet-width32（エンコーダ [1, 1, 1, 28]、中間 1、デコーダ [1, 1, 1, 1]）。
- 入力は 1 チャネル（グレースケール、[-1, 1]）。出力は入力＋残差。画像の大きさは 16 の倍数に反射パディングして処理する。

構成要素の寄与を調べるための選択肢（2026-10-08。既定値は元の NAFNet と同一で、既存の重みもそのまま読める）:
  - attn: "sca"（元）/ "none"（画像全体の情報を使わない）/ "mdta"（Restormer の転置した自己注意に置き換える）
  - gate: "simple"（SimpleGate、元）/ "gelu"（通常の活性化関数）
  - ffn: "simple"（元）/ "gdfn"（Restormer の GDFN）
  - time_cond: True で時刻 t を条件にする（Cold Diffusion の予測ネットワークとして使う。forward(x, t)）。
    t の正弦波埋め込みから、各ブロックの 2 つの正規化の後に掛ける拡大率と足すずらし量を作る（FiLM）。
    その層は 0 で初期化するので、学習の初めは時刻なしの NAFNet と同じ。
  - out_channels: 出力のチャネル数（既定は in_channels）。動画のボケで学習する版（2026-10-12）は 2
    （1 つ前の時刻 x̂_{k−1} と x̂_0）。どのチャネルも入力（1 チャネル）＋残差。
  - residual: False で出力に入力を足さない（条件付き DDPM の雑音 ε の予測。入力は x_t とボケ画像の 2 チャネル、2026-10-16）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deblur.models.restormer import GDFN, MDTA
from deblur.models.unet import get_time_embedding

T_EMB_DIM = 128
T_HIDDEN = 256


class LayerNorm2d(nn.Module):
    """チャネル方向の LayerNorm（各画素で正規化）。"""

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


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(
        self,
        c: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        attn: str = "sca",
        gate: str = "simple",
        ffn: str = "simple",
        heads: int = 1,
        t_dim: int | None = None,
    ) -> None:
        super().__init__()
        dw = c * dw_expand
        # SimpleGate はチャネルを半分にする。GELU のときは最初から半分のチャネルで作り、以降の形を同じにする
        mid = dw if gate == "simple" else dw // 2
        self.conv1 = nn.Conv2d(c, mid, 1)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.attn_type = attn
        if attn == "sca":
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        elif attn == "mdta":
            self.mdta = MDTA(dw // 2, heads)
        elif attn != "none":
            raise ValueError(f"未知の attn: {attn}")
        self.sg = SimpleGate() if gate == "simple" else nn.GELU()
        self.ffn_type = ffn
        if ffn == "simple":
            fc = c * ffn_expand
            self.conv4 = nn.Conv2d(c, fc if gate == "simple" else fc // 2, 1)
            self.conv5 = nn.Conv2d(fc // 2, c, 1)
        elif ffn == "gdfn":
            self.gdfn = GDFN(c, 2.66)
        else:
            raise ValueError(f"未知の ffn: {ffn}")
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.film = None
        if t_dim is not None:
            self.film = nn.Linear(t_dim, 4 * c)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, inp: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(inp)
        if self.film is not None:
            s1, b1, s2, b2 = self.film(t_emb)[:, :, None, None].chunk(4, dim=1)
            x = x * (1 + s1) + b1
        x = self.sg(self.conv2(self.conv1(x)))
        if self.attn_type == "sca":
            x = x * self.sca(x)
        elif self.attn_type == "mdta":
            x = self.mdta(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.norm2(y)
        if self.film is not None:
            x = x * (1 + s2) + b2
        x = self.gdfn(x) if self.ffn_type == "gdfn" else self.conv5(self.sg(self.conv4(x)))
        return y + x * self.gamma


class _Stage(nn.ModuleList):
    """ブロックの列（時刻の埋め込みを各ブロックに渡す）。パラメータ名は nn.Sequential と同じ（既存の重みを読めるように）。"""

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None) -> torch.Tensor:
        for b in self:
            x = b(x, t_emb)
        return x


class NAFNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        width: int = 32,
        enc_blocks: tuple[int, ...] = (1, 1, 1, 28),
        middle_blocks: int = 1,
        dec_blocks: tuple[int, ...] = (1, 1, 1, 1),
        attn: str = "sca",
        gate: str = "simple",
        ffn: str = "simple",
        time_cond: bool = False,
        out_channels: int | None = None,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.time_cond = time_cond
        self.residual = residual
        t_dim = T_HIDDEN if time_cond else None
        if time_cond:
            self.t_mlp = nn.Sequential(
                nn.Linear(T_EMB_DIM, T_HIDDEN), nn.SiLU(), nn.Linear(T_HIDDEN, T_HIDDEN), nn.SiLU()
            )

        def stage(c: int, n: int, level: int) -> _Stage:
            # MDTA のヘッド数は Restormer と同じく解像度が下がるごとに 2 倍（1, 2, 4, 8, …）
            kw = dict(attn=attn, gate=gate, ffn=ffn, heads=2**level, t_dim=t_dim)
            return _Stage([NAFBlock(c, **kw) for _ in range(n)])

        self.intro = nn.Conv2d(in_channels, width, 3, padding=1)
        self.ending = nn.Conv2d(width, out_channels or in_channels, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        c = width
        for level, n in enumerate(enc_blocks):
            self.encoders.append(stage(c, n, level))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, stride=2))
            c *= 2
        self.middle = stage(c, middle_blocks, len(enc_blocks))
        for i, n in enumerate(dec_blocks):
            level = len(dec_blocks) - 1 - i
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(stage(c, n, level))
        self.pad_multiple = 2 ** len(enc_blocks)

    def forward(self, inp: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        t_emb = None
        if self.time_cond:
            if t is None:
                raise ValueError("time_cond=True のモデルには時刻 t が必要")
            t_emb = self.t_mlp(get_time_embedding(t.float(), T_EMB_DIM))
        h, w = inp.shape[-2:]
        m = self.pad_multiple
        ph, pw = (m - h % m) % m, (m - w % m) % m
        x0 = F.pad(inp, (0, pw, 0, ph), mode="reflect")
        x = self.intro(x0)
        skips = []
        for enc, down in zip(self.encoders, self.downs, strict=True):
            x = enc(x, t_emb)
            skips.append(x)
            x = down(x)
        x = self.middle(x, t_emb)
        for dec, up, skip in zip(self.decoders, self.ups, reversed(skips), strict=True):
            x = dec(up(x) + skip, t_emb)
        x = self.ending(x) + x0 if self.residual else self.ending(x)
        return x[..., :h, :w]
