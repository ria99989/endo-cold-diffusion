"""Excel のグラフで論文の図を作る（2026-10-17、ユーザーの指示: 性能比較などの図は Excel で作る）。

手本は ICPE2026 論文の図（`研究/国際学会/ablation_study.xlsx` の Excel 既定の散布図）:
  マーカーは円・サイズ 5、1 系列目は accent1（#156082）、縦横の主目盛線（#D9D9D9）、グラフの枠線は薄い灰色、
  グラフタイトルなし、軸ラベルは太字、文字色は黒 65 %。フォントは手本では Aptos Narrow だが、
  ジャーナルは投稿規定（Arial・8〜12pt）に合わせて Arial にする（style="journal"）。

流れ:
  1. xlsxwriter で、データのシートと Excel のネイティブのグラフ（1 シートに 1 つ）を持つ .xlsx を作る。
     ユーザーは Excel でこの .xlsx を開いてそのまま手直しできる。
  2. Windows の Excel（COM、PowerShell）で各グラフのシートを PDF に書き出し、
     PyMuPDF でグラフの範囲に切り詰めて、.pdf（ベクター）・.png（600 dpi）・.tif（1200 dpi、線画）を保存する。

使い方:
    from deblur.excel_chart import ChartBook
    book = ChartBook("figures/journal/noise_comparison.xlsx", style="journal")
    book.add_data("data", header, rows)
    book.line_chart("psnr", x_col=1, series=[("Proposed", 3), ...], x_title=..., y_title=..., ...)
    book.close()
    book.export()   # figures/journal/noise_comparison_psnr.{pdf,png,tif}
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import xlsxwriter
from PIL import Image

# Office 2023 の既定のテーマの色（accent1〜6）。手本の 1 系列目は accent1
OFFICE_COLORS = ["#156082", "#E97132", "#196B24", "#0F9ED5", "#A02B93", "#4EA72E"]
GRID = "#D9D9D9"  # 目盛線（tx1 の lumMod 15 % / lumOff 85 %）
BORDER = "#D9D9D9"  # グラフ全体の枠線
TEXT = "#595959"  # 文字（tx1 の lumMod 65 % / lumOff 35 %）
AXIS_LINE = "#BFBFBF"  # 軸線（lumMod 25 % / lumOff 75 %）
MM = 72 / 25.4  # 1 mm のポイント数
PX_PER_PT = 96 / 72  # xlsxwriter のグラフの大きさは画素（96 dpi）

STYLES = {
    # 手本（ICPE）: 軸ラベル 10pt 太字、目盛り 9pt
    "icpe": {"font": "Aptos Narrow", "title": 10, "tick": 9, "legend": 9},
    # ジャーナル（Springer Nature）: Arial、8pt 以上
    # 8 pt を指定すると Excel の PDF では 7.9 pt になり規定の下限を割るので、目盛りと凡例は 8.5 pt（2026-10-23）
    "journal": {"font": "Arial", "title": 9, "tick": 8.5, "legend": 8.5},
}
# 手法ごとの見た目（色, 線種, マーカー）。図 3（雑音）と図 4（ボケの強さ）で同じ手法を同じ見た目にする（2026-10-23）。
# 投稿規定（色だけでなく模様でも区別する）に合わせ、比較手法は破線・点線、提案手法は実線にし、マーカーの形も手法ごとに変える
METHOD_LOOK = {
    "Blurry input": ("#7F7F7F", "round_dot", "circle"),
    "NAFNet (direct)": ("#0F9ED5", "dash", "square"),
    "Restormer (direct)": ("#156082", "dash", "diamond"),
    "Cond. DDPM (5 steps)": ("#4EA72E", "dash_dot", "triangle"),
    "Cond. DDPM (50 steps)": ("#196B24", "dash_dot", "x"),
    "RL (true PSF)": ("#7F7F7F", "long_dash", "none"),
    "Proposed (TransUNet)": ("#E97132", None, "circle"),
    "Proposed (NAFNet)": ("#A02B93", None, "triangle"),
}
# 塗りつぶすと形が分からなくなるマーカー（Excel は × や ＋ の背景の四角を塗る）
UNFILLED_MARKERS = {"x", "plus", "star"}
PNG_DPI = 600
TIFF_DPI = 1200
EXCEL_EXE = Path("/mnt/c/Program Files/Microsoft Office/root/Office16/EXCEL.EXE")


@dataclass
class Series:
    """1 系列。col はデータのシートの列番号（0 始まり）。"""

    name: str
    col: int
    color: str | None = None
    dash: str | None = None  # None（実線）/ "dash" / "round_dot" など（xlsxwriter の dash_type）
    marker: str = "circle"
    line: bool = True
    hollow: bool = False  # True で白抜きのマーカー（同じ形の塗りつぶしと区別する）


@dataclass
class ChartBook:
    path: str | Path
    style: str = "journal"
    sheets: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wb = xlsxwriter.Workbook(str(self.path))
        self.st = STYLES[self.style]
        self.data: dict[str, int] = {}  # シート名 → 行数

    def _font(self, size: float, bold: bool = False) -> dict:
        return {"name": self.st["font"], "size": size, "bold": bold, "color": TEXT}

    def add_data(self, name: str, header: list[str], rows: list[list]) -> None:
        ws = self.wb.add_worksheet(name)
        ws.write_row(0, 0, header)
        for i, r in enumerate(rows, start=1):
            ws.write_row(i, 0, r)
        ws.set_column(0, len(header) - 1, 14)
        self.data[name] = len(rows)

    def _axis(
        self, title: str, lo: float | None, hi: float | None, unit: float | None, fmt: str | None
    ) -> dict:
        ax: dict = {
            "name": title,
            "name_font": self._font(self.st["title"], bold=True),
            "num_font": self._font(self.st["tick"]),
            "major_gridlines": {"visible": True, "line": {"color": GRID, "width": 0.75}},
            "line": {"color": AXIS_LINE, "width": 0.75},
            "major_tick_mark": "none",
        }
        if lo is not None:
            ax["min"] = lo
        if hi is not None:
            ax["max"] = hi
        if unit is not None:
            ax["major_unit"] = unit
        if fmt is not None:
            ax["num_format"] = fmt
        return ax

    def line_chart(
        self,
        name: str,
        data_sheet: str,
        x_col: int,
        series: list[Series],
        x_title: str,
        y_title: str,
        width_mm: float = 84,
        height_mm: float = 70,
        x_range: tuple[float | None, float | None, float | None] = (None, None, None),
        y_range: tuple[float | None, float | None, float | None] = (None, None, None),
        x_fmt: str | None = None,
        y_fmt: str | None = None,
        vline: tuple[float, str] | None = None,
        legend: str | None = "bottom",
        plot_layout: dict | None = None,
        legend_layout: dict | None = None,
    ) -> None:
        """散布図（直線とマーカー）。vline=(x, ラベル) で縦の破線（凡例には出さない）を引く。

        系列が多いと Excel の自動配置では凡例が縦に並んでグラフが潰れるので、
        plot_layout・legend_layout（グラフ全体に対する比）で位置を指定する。
        """
        n = self.data[data_sheet]
        ch = self.wb.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
        for i, s in enumerate(series):
            ch.add_series(self._series(s, i, data_sheet, x_col, n))
        if vline is not None:
            # 縦線は y 軸の範囲の両端を結ぶ 2 点の系列としてデータのシートの右に書く
            ws = self.wb.get_worksheet_by_name(data_sheet)
            col = 30 + len(self.sheets) * 2
            ws.write_row(0, col, ["vline_x", "vline_y"])
            ws.write_column(1, col, [vline[0], vline[0]])
            ws.write_column(1, col + 1, [y_range[0], y_range[1]])
            ch.add_series(
                {
                    "name": vline[1],
                    "categories": [data_sheet, 1, col, 2, col],
                    "values": [data_sheet, 1, col + 1, 2, col + 1],
                    "line": {"color": "#7F7F7F", "width": 1, "dash_type": "dash"},
                    "marker": {"type": "none"},
                }
            )
        xa = self._axis(x_title, *x_range, x_fmt)
        if x_range[0] is not None and x_range[0] < 0:
            xa["crossing"] = x_range[0]  # 負の値のある横軸でも、縦軸は左端に置く（2026-12-02）
        ch.set_x_axis(xa)
        ya = self._axis(y_title, *y_range, y_fmt)
        if y_range[0] is not None:
            ya["crossing"] = y_range[0]  # 横軸は下端に置く
        ch.set_y_axis(ya)
        if legend is None:
            ch.set_legend({"none": True})
        else:
            lg: dict = {"position": legend, "font": self._font(self.st["legend"])}
            if vline is not None:
                lg["delete_series"] = [len(series)]
            if legend_layout is not None:
                lg["layout"] = legend_layout
            ch.set_legend(lg)
        ch.set_title({"none": True})
        ch.set_chartarea({"border": {"color": BORDER, "width": 0.75}, "fill": {"color": "white"}})
        pa: dict = {"fill": {"none": True}}
        if plot_layout is not None:
            pa["layout"] = (
                plot_layout  # グラフ全体に対する比（x, y, width, height）。軸ラベルは含まない
            )
        ch.set_plotarea(pa)
        ch.set_size({"width": width_mm * MM * PX_PER_PT, "height": height_mm * MM * PX_PER_PT})
        ws = self.wb.add_worksheet(name)
        ws.insert_chart(0, 0, ch, {"x_offset": 0, "y_offset": 0, "object_position": 3})
        self.sheets.append(name)

    def _series(self, s: Series, i: int, data_sheet: str, x_col: int, n: int) -> dict:
        """1 系列の xlsxwriter の設定（線・マーカーの見た目）。"""
        color = s.color or OFFICE_COLORS[i % len(OFFICE_COLORS)]
        line = {"color": color, "width": 1.25} if s.line else {"none": True}
        if s.line and s.dash:
            line["dash_type"] = s.dash
        return {
            "name": s.name,
            "categories": [data_sheet, 1, x_col, n, x_col],
            "values": [data_sheet, 1, s.col, n, s.col],
            "line": line,
            "marker": {
                "type": s.marker,
                "size": 6 if s.marker in UNFILLED_MARKERS else 5,
                "fill": (
                    {"color": "white"}
                    if s.hollow
                    else {"none": True}
                    if s.marker in UNFILLED_MARKERS
                    else {"color": color}
                ),
                "border": {"color": color, "width": 1.0 if s.hollow else 0.75},
            },
        }

    def legend_chart(
        self,
        name: str,
        data_sheet: str,
        series: list[Series],
        width_mm: float = 174,
        height_mm: float = 14,
    ) -> None:
        """凡例だけのグラフ。左右に並べた部分図の下に、共通の凡例を 1 つ横に並べて置くために使う（2026-11-07）。

        系列の値は空の列を指すので点も線も描かれず、Excel が凡例を横に並べて折り返す。
        """
        ch = self.wb.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
        empty = 90  # どのデータのシートでも使っていない列
        for i, s in enumerate(series):
            opts = self._series(s, i, data_sheet, empty, 1)
            opts["values"] = [data_sheet, 1, empty, 1, empty]
            ch.add_series(opts)
        hidden = {"visible": False, "major_gridlines": {"visible": False}}
        ch.set_x_axis(hidden)
        ch.set_y_axis(hidden)
        ch.set_legend(
            {
                "position": "bottom",
                "font": self._font(self.st["legend"]),
                "layout": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
            }
        )
        ch.set_title({"none": True})
        ch.set_chartarea({"border": {"none": True}, "fill": {"color": "white"}})
        ch.set_plotarea(
            {
                "layout": {"x": 0.0, "y": 0.0, "width": 0.01, "height": 0.01},
                "fill": {"none": True},
                "border": {"none": True},
            }
        )
        ch.set_size({"width": width_mm * MM * PX_PER_PT, "height": height_mm * MM * PX_PER_PT})
        ws = self.wb.add_worksheet(name)
        ws.insert_chart(0, 0, ch, {"x_offset": 0, "y_offset": 0, "object_position": 3})
        self.sheets.append(name)

    def close(self) -> None:
        self.wb.close()

    def export(self, out_base: str | Path | None = None) -> list[Path]:
        """Excel で各グラフのシートを PDF にし、グラフの範囲に切り詰めて pdf・png・tif を保存する。"""
        return export_charts(self.path, self.sheets, out_base)


def export_charts(
    xlsx: str | Path, sheets: list[str], out_base: str | Path | None = None
) -> list[Path]:
    """既存の .xlsx の各シートのグラフを <out_base>_<シート名>.{pdf,png,tif} に書き出す。

    ChartBook で作れない種類のグラフ（棒グラフなど）を xlsxwriter で直接作ったときにも使う。
    """
    xlsx = Path(xlsx)
    if not EXCEL_EXE.exists():
        # Excel の無い環境（公開版を他の人が動かす場合など）では、.xlsx だけ残して書き出しを飛ばす
        print(f"Excel が無いので図の書き出しを飛ばす（{xlsx} は保存済み）")
        return []
    import fitz  # PyMuPDF

    base = Path(out_base) if out_base else xlsx.with_suffix("")
    outs: list[Path] = []
    # Excel の書き出しは Windows から見える場所に置く必要があるので、出力先に一時フォルダを作る
    with tempfile.TemporaryDirectory(dir=base.parent, prefix=".excel_") as tmp:
        raw = Path(tmp)
        _excel_export_pdfs(xlsx, sheets, raw)
        for sheet in sheets:
            src = fitz.open(raw / f"{sheet}.pdf")
            rect = _content_rect(src[0])  # 切り詰める範囲は、透明な枠を含めたグラフ全体
            _drop_invisible_frame(src)
            dst = fitz.open()
            dst.new_page(width=rect.width, height=rect.height).show_pdf_page(
                fitz.Rect(0, 0, rect.width, rect.height), src, 0, clip=rect
            )
            stem = base.parent / f"{base.name}_{sheet}"
            ext = {
                e: stem.parent / f"{stem.name}{e}" for e in (".pdf", ".png", ".tif")
            }  # 名前の「.」対策
            dst.save(ext[".pdf"])
            p = dst[0]
            p.get_pixmap(dpi=PNG_DPI, alpha=False).save(ext[".png"])
            pix = p.get_pixmap(dpi=TIFF_DPI, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            img.save(
                ext[".tif"],
                format="TIFF",
                compression="tiff_lzw",
                dpi=(TIFF_DPI, TIFF_DPI),
            )
            outs += list(ext.values())
            src.close()
            dst.close()
    return outs


def _drop_invisible_frame(doc) -> None:
    """Excel の PDF にある、グラフ全体を囲む透明（不透明度 0）の 0.14 pt の枠を消す。

    見えないが PDF の線としては残り、投稿規定（線は 0.3 pt 以上）の検査に引っかかるため（2026-10-23）。
    """
    import re

    pat = re.compile(rb"0\.14 w\r?\n/GS\d+ gs\r?\n0 G\r?\n\s*[\d. ]+ re\r?\nS\r?\n")
    for xref in doc[0].get_contents():
        s = doc.xref_stream(xref)
        new, n = pat.subn(b"", s)
        if n:
            doc.update_stream(xref, new)


def _content_rect(page):
    """ページに描かれたもの（グラフの枠線を含む）の外接矩形。"""
    import fitz

    rect = fitz.Rect()
    for d in page.get_drawings():
        rect |= d["rect"]
    for b in page.get_text("blocks"):
        rect |= fitz.Rect(b[:4])
    return rect


def _win(path: Path) -> str:
    return subprocess.run(
        ["wslpath", "-w", str(path.resolve())], capture_output=True, text=True, check=True
    ).stdout.strip()


def _excel_export_pdfs(xlsx: Path, sheets: list[str], out_dir: Path) -> None:
    """Windows の Excel（COM）で、指定したシートをそれぞれ PDF に書き出す（余白 0、1 ページに収める）。"""
    if not EXCEL_EXE.exists():
        raise FileNotFoundError(f"Excel が見つからない: {EXCEL_EXE}")
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "$xl = New-Object -ComObject Excel.Application",
        "$xl.Visible = $false",
        "$xl.DisplayAlerts = $false",
        "try {",
        f"  $wb = $xl.Workbooks.Open('{_win(xlsx)}', 0, $true)",
    ]
    for s in sheets:
        pdf = _win(out_dir) + f"\\{s}.pdf"
        lines += [
            f"  $ws = $wb.Worksheets.Item('{s}')",
            "  $ch = $ws.ChartObjects(1)",
            "  $ws.PageSetup.PrintArea = $ch.TopLeftCell.Address() + ':' + "
            "$ch.BottomRightCell.Address()",
            "  $ws.PageSetup.LeftMargin = 0; $ws.PageSetup.RightMargin = 0",
            "  $ws.PageSetup.TopMargin = 0; $ws.PageSetup.BottomMargin = 0",
            "  $ws.PageSetup.HeaderMargin = 0; $ws.PageSetup.FooterMargin = 0",
            "  $ws.PageSetup.Zoom = 100",
            f"  $ws.ExportAsFixedFormat(0, '{pdf}')",
        ]
    lines += [
        "  $wb.Close($false)",
        "} finally {",
        "  $xl.Quit()",
        "  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($xl)",
        "}",
    ]
    ps1 = out_dir / "export.ps1"
    ps1.write_text("﻿" + "\r\n".join(lines), encoding="utf-8")
    subprocess.run(
        [
            "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            _win(ps1),
        ],
        check=True,
        timeout=300,
    )
