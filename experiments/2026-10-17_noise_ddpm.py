"""雑音があるときの比較: 条件付き DDPM と提案手法（2026-10-17）。

背景: ジャーナルで「雑音に強い」と主張するため、雑音の強さを変えたときの比較に条件付き DDPM（研究メモ §29）を加える。
提案手法・直接回帰の結果は experiments/2026-10-16_noise_final.py の画像ごとの記録（results/noise_final/rows.json）を使い、
同じ画像（EDD2020 の 97 枚、splits/edd_sweep.txt、σ=2.0、雑音 0〜0.1）で条件付き DDPM を画像ごとに評価して並べる。

条件付き DDPM: EMA の重み、DDIM（η=0）で S=5 と S=50。初期値の乱数はシード 0
  （experiments/2026-10-16_cond_ddpm_eval.py と同じ）。S=5 ではシード 1・2 も回し、
  同じ入力から出る画像のばらつき（画素ごとの標準偏差 [0,255]、PSNR の最大−最小）を雑音ごとに測る。

実行:
  python experiments/2026-10-17_noise_ddpm.py           （約 40 分）
  python experiments/2026-10-17_noise_ddpm.py --smoke   （各雑音 2 枚）
  python experiments/2026-10-17_noise_ddpm.py --report  （表と図）
出力: results/noise_ddpm/rows.json、results/noise_ddpm_2026-10-17.md、
      paper/journal/tables/noise_comparison.csv、figures/journal/noise_comparison.xlsx（Excel のグラフ）と noise_comparison_{psnr,lpips}.{pdf,png,tif}
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.ddpm import ConditionalDDPM  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.seed import set_seed  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nf = _load("noise_final", "2026-10-16_noise_final.py")
cd = _load("cond_ddpm_eval", "2026-10-16_cond_ddpm_eval.py")
tc = nf.tc

OUT_DIR = ROOT / "results/noise_ddpm"
REPORT = ROOT / "results/noise_ddpm_2026-10-17.md"
CSV_OUT = ROOT / "paper/journal/tables/noise_comparison.csv"
FIG = ROOT / "figures/journal/noise_comparison"
NOISES = nf.NOISES
STEPS = (5, 50)
SPREAD_STEPS = 5
SEEDS = (0, 1, 2)

# 表に並べる方法（rows.json のキー → 表の名前）。DDPM はこのスクリプトで追加する
FINAL_KEYS = {
    "ボケ入力": "Blurry input",
    "NAFNet（直接回帰）": "NAFNet (direct)",
    "Restormer（直接回帰）": "Restormer (direct)",
    "DDPM S=5": "Cond. DDPM (5 steps)",
    "DDPM S=50": "Cond. DDPM (50 steps)",
    "unet_v2|最終版": "Proposed (TransUNet)",
    "tcnaf_indep|最終版": "Proposed (NAFNet)",
}


@torch.no_grad()
def evaluate(dev: str, per_set: int | None) -> list[dict]:
    run = cd.find_run()
    cfg = load_config(run / "config.yaml")
    model = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    model.load_state_dict(
        torch.load(run / "checkpoints/ema_last.pt", map_location=dev, weights_only=True)
    )
    dc = cfg.diffusion
    dd = ConditionalDDPM(dc.ddpm_timesteps, dc.ddpm_beta_start, dc.ddpm_beta_end, dev)
    sc = tc.Scorer(dev, border=8)  # 端 8 画素を除く（研究メモ §35）

    def score(gt, img) -> list[float]:
        sc.acc.clear()
        sc.add("x", gt, img)
        return [sc.acc["x"][i][0] for i in range(3)]

    rows: list[dict] = [{"meta": {"run": run.name, "weights": "checkpoints/ema_last.pt"}}]
    for noise in NOISES:
        paths = nf.files_of(noise)
        for p in paths[:per_set] if per_set else paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            row: dict = {"noise": noise, "stem": p.stem, "m": {}}
            for s in STEPS:
                img = to_uint8(dd.sample(model, y, s, cd.gen(0))[0])
                row["m"][f"DDPM S={s}"] = score(gt, img)
                if s == SPREAD_STEPS:
                    imgs = [img] + [
                        to_uint8(dd.sample(model, y, s, cd.gen(k))[0]) for k in SEEDS[1:]
                    ]
                    stack = np.stack([np.asarray(im, dtype=np.float64) for im in imgs])
                    ps = [score(gt, im)[0] for im in imgs]
                    row["spread"] = {
                        "pixel_std": float(stack.std(axis=0).mean()),
                        "psnr_range": float(max(ps) - min(ps)),
                    }
            rows.append(row)
        print(f"雑音 {noise} 完了（{len(rows) - 1} 枚）", flush=True)
    return rows


def merged() -> tuple[dict, dict[str, list[dict]]]:
    """noise_final の画像ごとの記録に DDPM を合わせる（雑音とファイル名で対応させる）。"""
    fin = json.loads((ROOT / "results/noise_final/rows.json").read_text(encoding="utf-8"))
    dd = json.loads((OUT_DIR / "rows.json").read_text(encoding="utf-8"))
    ddmap = {(r["noise"], r["stem"]): r for r in dd[1:]}
    by: dict[str, list[dict]] = {}
    for r in fin[1:]:
        d = ddmap[(r["noise"], r["stem"])]
        by.setdefault(r["noise"], []).append(
            {**r, "m": {**r["m"], **d["m"]}, "spread": d["spread"]}
        )
    assert all(len(v) == len(ddmap) // len(NOISES) for v in by.values()), "画像の集合が一致しない"
    return {"final": fin[0]["meta"], "ddpm": dd[0]["meta"]}, by


def stats(rs: list[dict], m: str) -> dict:
    a = np.mean([r["m"][m] for r in rs], axis=0)
    return {
        "psnr": a[0],
        "ssim": a[1],
        "lpips": a[2],
        "below": float(np.mean([r["m"][m][0] < r["m"]["ボケ入力"][0] for r in rs])),
        "min": min(r["m"][m][0] for r in rs),
        "n": len(rs),
    }


def figure(by: dict[str, list[dict]]) -> None:
    """Excel のグラフ（ICPE の図と同じ書式、Arial）で PSNR と LPIPS の雑音への依存を描く。"""
    from deblur.excel_chart import METHOD_LOOK, ChartBook, Series

    methods = list(FINAL_KEYS)
    header = ["noise"] + [f"{FINAL_KEYS[m]} {k}" for k in ("PSNR", "LPIPS") for m in methods]
    rows = [
        [float(n)] + [stats(by[n], m)[k] for k in ("psnr", "lpips") for m in methods]
        for n in NOISES
    ]
    # 方法 → (色, 線種, マーカー)。図 4 と共通（deblur.excel_chart.METHOD_LOOK）
    look = {m: METHOD_LOOK[FINAL_KEYS[m]] for m in methods}

    def series(offset: int, skip: tuple[str, ...] = ()) -> list[Series]:
        return [
            Series(FINAL_KEYS[m], 1 + offset + i, *look[m])
            for i, m in enumerate(methods)
            if m not in skip
        ]

    book = ChartBook(FIG.with_suffix(".xlsx"), style="journal")
    book.add_data("data", header, rows)
    common = {
        "x_title": "Noise standard deviation",
        "x_range": (0, 0.1, 0.02),
        "vline": (0.05, "Max. training noise"),
        # 凡例は a・b の下に 1 つだけ横に並べる（legend シート。paper/journal/make_figures.py で下に置く）。
        # 各部分図の凡例は消し、その分グラフを広くする（2026-11-07。以前は各部分図に縦 1 列の凡例があり、グラフが潰れていた）
        "height_mm": 72,
        "legend": None,
        "plot_layout": {"x": 0.17, "y": 0.05, "width": 0.79, "height": 0.72},
    }
    book.line_chart(
        "psnr", "data", 0, series(0), y_title="PSNR (dB)", y_range=(24, 38, 2), **common
    )
    # 入力の LPIPS（0.30〜0.63）は他と離れすぎて軸が潰れるので描かない
    book.line_chart(
        "lpips",
        "data",
        0,
        series(len(methods), ("ボケ入力",)),
        y_title="LPIPS",
        y_range=(0.05, 0.25, 0.05),
        y_fmt="0.00",
        **common,
    )
    book.legend_chart("legend", "data", series(0), width_mm=170, height_mm=12)
    book.close()
    for f in book.export():
        print("✅", f)


def report() -> None:
    meta, by = merged()
    L = [
        "# 雑音があるときの比較: 条件付き DDPM と提案手法（2026-10-17）",
        "",
        "スクリプト: `experiments/2026-10-17_noise_ddpm.py`。EDD2020 の 97 枚（`splits/edd_sweep.txt`）、ボケ σ=2.0、"
        "雑音は [-1,1] 尺度の標準偏差（学習は U(0, 0.05)。**0.07・0.1 は学習の範囲外**）。"
        "提案手法・直接回帰は `results/noise_final/rows.json`（`experiments/2026-10-16_noise_final.py`）の画像ごとの記録。"
        f"条件付き DDPM は `{meta['ddpm']['run']}/{meta['ddpm']['weights']}`（EMA）、DDIM η=0、シード 0。",
        "",
        "提案手法 = 最終版（推定ネットワーク＋適応 λ＋適応的な RL-DC、5 ステップ）。",
        "",
    ]
    methods = list(FINAL_KEYS)
    for key, name, f in (
        ("psnr", "PSNR [dB]", "{:.2f}"),
        ("ssim", "SSIM", "{:.4f}"),
        ("lpips", "LPIPS", "{:.4f}"),
    ):
        L += [f"## {name}（平均、各雑音で最良を太字）", ""]
        L += ["| 方法 | " + " | ".join(NOISES) + " |", "|---|" + "---|" * len(NOISES)]
        best = {}
        for n in NOISES:
            vals = {m: stats(by[n], m)[key] for m in methods[1:]}
            best[n] = (min if key == "lpips" else max)(vals, key=vals.get)
        for m in methods:
            cells = []
            for n in NOISES:
                v = f.format(stats(by[n], m)[key])
                cells.append(f"**{v}**" if best[n] == m else v)
            L.append(f"| {FINAL_KEYS[m]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## 入力より PSNR が下がった画像の割合 / 最低 PSNR [dB]", ""]
    L += ["| 方法 | " + " | ".join(NOISES) + " |", "|---|" + "---|" * len(NOISES)]
    for m in methods[1:]:
        cells = [f"{stats(by[n], m)['below']:.0%} / {stats(by[n], m)['min']:.1f}" for n in NOISES]
        L.append(f"| {FINAL_KEYS[m]} | " + " | ".join(cells) + " |")
    L += ["", "## 雑音 0 からの悪化（雑音 0.05 と 0.1 の値 − 雑音 0 の値）", ""]
    L += ["| 方法 | ΔPSNR 0.05 | ΔPSNR 0.1 | ΔLPIPS 0.05 | ΔLPIPS 0.1 |", "|---|---|---|---|---|"]
    for m in methods[1:]:
        s0, s5, s10 = (stats(by[n], m) for n in ("0.0", "0.05", "0.1"))
        L.append(
            f"| {FINAL_KEYS[m]} | {s5['psnr'] - s0['psnr']:+.2f} | {s10['psnr'] - s0['psnr']:+.2f} | "
            f"{s5['lpips'] - s0['lpips']:+.4f} | {s10['lpips'] - s0['lpips']:+.4f} |"
        )
    L += [
        "",
        f"## 条件付き DDPM（S={SPREAD_STEPS}）の乱数による違い（シード {len(SEEDS)} 通り）",
        "",
    ]
    L += ["| 雑音 | 画素ごとの標準偏差 [0–255] | PSNR の最大−最小 [dB] |", "|---|---|---|"]
    for n in NOISES:
        sp = [r["spread"] for r in by[n]]
        L.append(
            f"| {n} | {np.mean([s['pixel_std'] for s in sp]):.2f} | "
            f"{np.mean([s['psnr_range'] for s in sp]):.2f} |"
        )
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("✅", REPORT)
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["method", "noise", "psnr", "ssim", "lpips", "frac_below_input", "min_psnr", "n"]
        )
        for m in methods:
            for n in NOISES:
                s = stats(by[n], m)
                w.writerow(
                    [
                        FINAL_KEYS[m],
                        n,
                        f"{s['psnr']:.2f}",
                        f"{s['ssim']:.4f}",
                        f"{s['lpips']:.4f}",
                        f"{s['below']:.3f}",
                        f"{s['min']:.2f}",
                        s["n"],
                    ]
                )
    print("✅", CSV_OUT)
    figure(by)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    rows = evaluate(dev, 2 if a.smoke else None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / ("rows_smoke.json" if a.smoke else "rows.json")
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("✅", out)


if __name__ == "__main__":
    main()
