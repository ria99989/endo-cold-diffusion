"""論文用 matplotlib スタイル（英語・固定サイズ・固定配色）。

スタイルは 2 種類:
  - "thesis":  修士論文・一般用。Times New Roman、本文 8pt・目盛 7pt、幅は FIG_WIDTH（3.5 / 7.16 in）
  - "journal": Springer Nature（Discover Artificial Intelligence）用。Arial、全文字 8pt 以上、
               幅は JOURNAL_FIG_WIDTH（84 / 174 mm）、PNG は 600 dpi。提出用に TIFF も出せる

使い方:
    from deblur.plotting import FIG_WIDTH, JOURNAL_FIG_WIDTH, apply_paper_style, save_figure
    apply_paper_style()              # 修論用（既定）
    apply_paper_style("journal")     # ジャーナル用
    fig, ax = plt.subplots(figsize=(JOURNAL_FIG_WIDTH["single"], 2.2))
    ...
    save_figure(fig, "figures/journal/psnr_vs_alpha")   # .pdf・.png・.tif（線画 1200 dpi）を出力
    save_figure(fig, "figures/journal/compare", artwork="combination")  # 写真を含む図の .tif は 600 dpi
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

# WSL からは Windows のフォントを直接登録する（WSL 側に Times が無いため）
TIMES_FONT_FILES = [
    "/mnt/c/Windows/Fonts/times.ttf",
    "/mnt/c/Windows/Fonts/timesbd.ttf",
    "/mnt/c/Windows/Fonts/timesi.ttf",
    "/mnt/c/Windows/Fonts/timesbi.ttf",
]

ARIAL_FONT_FILES = [
    "/mnt/c/Windows/Fonts/arial.ttf",
    "/mnt/c/Windows/Fonts/arialbd.ttf",
    "/mnt/c/Windows/Fonts/ariali.ttf",
    "/mnt/c/Windows/Fonts/arialbi.ttf",
]

MM_PER_INCH = 25.4

# 図の幅 [inch]。thesis 用（IEEE 2 段組基準）
FIG_WIDTH = {"single": 3.5, "double": 7.16}
# journal 用。Springer Nature の図版規定（39 / 84 / 129 / 174 mm、高さ 234 mm 以下）
JOURNAL_FIG_WIDTH = {
    "small": 39 / MM_PER_INCH,
    "single": 84 / MM_PER_INCH,
    "one_half": 129 / MM_PER_INCH,
    "double": 174 / MM_PER_INCH,
}
JOURNAL_MAX_HEIGHT = 234 / MM_PER_INCH

# thesis: 本文 8pt・注記 7pt。journal: 規定が 8〜12pt なので全て 8pt 以上
FONT_SIZE = 8
SMALL_FONT_SIZE = 7
JOURNAL_FONT_SIZE = 8

# Okabe–Ito 配色（色覚多様性に配慮）。手法ごとの色は METHOD_COLORS で固定する。
COLORS = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
METHOD_COLORS = {
    "Proposed": COLORS["vermillion"],
    "Cold Diffusion": COLORS["blue"],
    "DDPM": COLORS["green"],
    "RL": COLORS["orange"],
    "Blurry": COLORS["black"],
}
CYCLE = [COLORS[k] for k in ("vermillion", "blue", "green", "orange", "purple", "skyblue", "black")]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def _register(files: list[str]) -> bool:
    """フォントファイルを matplotlib に登録し、1 つでも登録できたかを返す。"""
    found = False
    for path in files:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            found = True
    return found


def _font_params(style: str) -> dict[str, object]:
    """スタイルごとのフォント・文字サイズの rcParams。"""
    if style == "thesis":
        family = "Times New Roman" if _register(TIMES_FONT_FILES) else "STIXGeneral"
        return {
            "font.family": "serif",
            "font.serif": [family, "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": SMALL_FONT_SIZE,
            "ytick.labelsize": SMALL_FONT_SIZE,
            "legend.fontsize": SMALL_FONT_SIZE,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.constrained_layout.use": False,
        }
    if style == "journal":
        family = "Arial" if _register(ARIAL_FONT_FILES) else "DejaVu Sans"
        return {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Helvetica", "DejaVu Sans"],
            # 数式も Arial に揃える
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.sf": family,
            "mathtext.cal": family,  # 未指定だと cursive を探して警告が出る
            "font.size": JOURNAL_FONT_SIZE,
            "axes.titlesize": JOURNAL_FONT_SIZE,
            "axes.labelsize": JOURNAL_FONT_SIZE,
            "xtick.labelsize": JOURNAL_FONT_SIZE,
            "ytick.labelsize": JOURNAL_FONT_SIZE,
            "legend.fontsize": JOURNAL_FONT_SIZE,
            # 写真と線画の組み合わせは 600 dpi 以上（線画は PDF のベクターで提出する）
            "savefig.dpi": 600,
            # 規定の幅（84 / 174 mm）ちょうどで出力するため、余白の自動切り詰めはせず
            # constrained layout で図の内側に収める
            "savefig.bbox": "standard",
            "figure.constrained_layout.use": True,
        }
    raise ValueError(f"未知のスタイル: {style}（'thesis' か 'journal'）")


def apply_paper_style(style: str = "thesis") -> None:
    """論文用の rcParams を適用する。図を作る前に必ず 1 回呼ぶこと。

    Args:
        style: "thesis"（修論・Times New Roman）か "journal"（Springer Nature・Arial）。
    """
    mpl.rcParams.update(
        {
            **_font_params(style),
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.grid": True,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.4,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # 投稿システムで弾かれないよう TrueType を埋め込む
            "ps.fonttype": 42,
        }
    )


# Springer Nature の図版規定の解像度 [dpi]
TIFF_DPI = {
    "line": 1200,  # 線画（グラフ・模式図）
    "combination": 600,  # 写真＋文字・線（復元画像の比較図など）
    "halftone": 300,  # 写真のみ
}
Artwork = Literal["line", "combination", "halftone"]


def save_tiff(fig: plt.Figure, path: str | Path, artwork: Artwork) -> Path:
    """提出用 TIFF を保存する（RGB・LZW 圧縮・図の種類に応じた解像度）。

    matplotlib の出力は RGBA なので、投稿システムで問題にならないよう白背景の RGB に変換する。
    """
    dpi = TIFF_DPI[artwork]
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    with Image.open(buf) as img:
        rgb = Image.new("RGB", img.size, "white")
        rgb.paste(img, mask=img.getchannel("A") if img.mode == "RGBA" else None)
    out = Path(path).with_suffix(".tif")
    rgb.save(out, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    return out


def save_figure(
    fig: plt.Figure, path_without_ext: str | Path, artwork: Artwork = "line"
) -> list[Path]:
    """図を PDF（ベクター）・PNG（確認用）・TIFF で保存し、保存先を返す。

    TIFF は必ず保存する（ユーザーの指示、2026-10-09）。

    Args:
        fig: 保存する図。
        path_without_ext: 拡張子なしの保存先。
        artwork: TIFF の解像度を決める図の種類。
            "line"（グラフ, 1200 dpi）/ "combination"（写真＋文字, 600 dpi）/ "halftone"（写真のみ, 300 dpi）。
    """
    base = Path(path_without_ext)
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [base.with_suffix(".pdf"), base.with_suffix(".png")]
    for out in outputs:
        fig.savefig(out)
    outputs.append(save_tiff(fig, base, artwork))
    return outputs
