"""査読者 1 の 1 への回答用: 雑音の強さごとの元の Cold Diffusion（CD）と提案手法（PM）（2026-11-26）。

「観測ノイズが大きい条件では PM が CD の限界を超える」ことを、雑音 σn = 0〜0.1 の曲線で示す。
特に学習の範囲の外（σn = 0.07・0.1）で、改良 TransUNet の CD は観測ノイズを最後まで持ち越して PSNR が大きく下がり、
PM（適応 λ＋RL-DC）はそれを防ぐ（σn = 0.1 で 28.01 → 30.40 dB）。
データ: results/noise_final/rows.json（experiments/2026-10-16_noise_final.py、EDD2020 の 97 枚、σ=2.0、学習し直した重み）。
  CD = 「RL-DC なし・λ=1」、PM = 「最終版」。PSNR・LPIPS は端 8 画素を除いた値（画像ごとの平均）。

図は Excel のネイティブのグラフ（ユーザーの指示: 性能比較の図は Excel で作る）。図 3（雑音）と同じ体裁。
実行: python experiments/2026-11-26_cd_vs_pm_noise_chart.py
出力: figures/journal/cd_vs_pm_noise.xlsx → cd_vs_pm_noise_{psnr,lpips,legend}.{pdf,png,tif}、
      results/cd_vs_pm_noise_2026-11-26.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.excel_chart import ChartBook, Series  # noqa: E402

NOISES = ("0.0", "0.01", "0.02", "0.03", "0.04", "0.05", "0.07", "0.1")
COLS = [  # (rows.json の方法名, 凡例, 色, 線種, マーカー, 白抜き)
    ("ボケ入力", "Blurred input", "#7F7F7F", "round_dot", "circle", False),
    ("unet_v2|RL-DC なし・λ=1", "Cold Diffusion (TransUNet)", "#E97132", "dash", "circle", True),
    ("unet_v2|最終版", "Proposed (TransUNet)", "#E97132", None, "circle", False),
    ("tcnaf_indep|RL-DC なし・λ=1", "Cold Diffusion (NAFNet)", "#A02B93", "dash", "triangle", True),
    ("tcnaf_indep|最終版", "Proposed (NAFNet)", "#A02B93", None, "triangle", False),
]


def main() -> None:
    rows = json.loads((ROOT / "results/noise_final/rows.json").read_text(encoding="utf-8"))[1:]
    table = []
    for nz in NOISES:
        rr = [x for x in rows if x["noise"] == nz]
        line: list = [float(nz)]
        for key, *_ in COLS:
            v = np.array([x["m"][key] for x in rr])
            line += [float(v[:, 0].mean()), float(v[:, 2].mean())]
        table.append(line)

    header = ["noise"] + [f"{name}_{m}" for _, name, *_ in COLS for m in ("psnr", "lpips")]
    book = ChartBook(ROOT / "figures/journal/cd_vs_pm_noise.xlsx", style="journal")
    book.add_data("data", header, table)
    for j, (metric, title, fmt, yr) in enumerate(
        (("psnr", "PSNR (dB)", "0", (24, 38, 2)), ("lpips", "LPIPS", "0.00", (0, 0.6, 0.1)))
    ):
        book.line_chart(
            metric,
            "data",
            x_col=0,
            series=[
                Series(name, 1 + 2 * i + j, color, dash, marker, hollow=hollow)
                for i, (_, name, color, dash, marker, hollow) in enumerate(COLS)
            ],
            x_title="Noise level σn",
            y_title=title,
            height_mm=72,
            x_range=(0, 0.1, 0.02),
            y_range=yr,
            x_fmt="0.00",
            y_fmt=fmt,
            legend=None,
            plot_layout={"x": 0.17, "y": 0.05, "width": 0.79, "height": 0.72},
        )
    book.legend_chart(
        "legend",
        "data",
        [
            Series(name, 1 + 2 * i, color, dash, marker, hollow=hollow)
            for i, (_, name, color, dash, marker, hollow) in enumerate(COLS)
        ],
        width_mm=170,
        height_mm=12,
    )
    book.close()
    for f in book.export():
        print("✅", f)

    L = [
        "# 雑音の強さごとの元の Cold Diffusion（CD）と提案手法（PM）（2026-11-26）\n",
        "EDD2020 の 97 枚、σ=2.0。PSNR [dB] / LPIPS（端 8 画素を除く）。σn = 0.07・0.1 は学習の範囲（0〜0.05）の外。\n",
        "| σn | " + " | ".join(name for _, name, *_ in COLS) + " |",
        "|---" * (len(COLS) + 1) + "|",
    ]
    for line in table:
        cells = [f"{line[1 + 2 * i]:.2f} / {line[2 + 2 * i]:.4f}" for i in range(len(COLS))]
        L.append(f"| {line[0]:g} | " + " | ".join(cells) + " |")
    (ROOT / "results/cd_vs_pm_noise_2026-11-26.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8"
    )
    print("\n".join(L))


if __name__ == "__main__":
    main()
