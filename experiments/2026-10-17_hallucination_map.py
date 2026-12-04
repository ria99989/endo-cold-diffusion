"""Bhadra らの定義によるハルシネーションの評価と分布図（2026-10-17）。

定義（Bhadra, Kelkar, Brooks, Anastasio, "On hallucinations in tomographic image reconstruction",
IEEE Trans. Med. Imaging 40(11):3249–3260, 2021、arXiv:2012.00646）:
  - 演算 H の特異値分解で、特異値が許容値以下の特異ベクトルが張る空間を「一般化した零空間」N_P(H)、
    その直交補空間を「一般化した測定空間」とする。射影 P_meas = H_P⁺H、P_null = I − H_P⁺H（式 11・12）。
    零空間の成分は観測からは安定に推定できず、事前知識（学習）だけで決まる。
  - 測定空間のハルシネーションの分布図: θ̂_meas − θ̂_tp（θ̂_tp は打ち切った擬似逆行列の解 H_P⁺ g。式 17）
  - 零空間のハルシネーションの分布図: 1(θ̂_null) ⊙ (θ̂_null − θ_null)（式 21、正解が必要）

ガウシアンボケへの当てはめ（本スクリプトの設定）:
  - 周期境界の畳み込みでは特異ベクトルはフーリエの成分、特異値は伝達関数 |H(f)| = exp(−2π²σ²|f|²)。
    境界の影響を減らすため、画像を鏡像で 2 倍（200×200）に広げてから FFT し、射影の後で元の範囲に戻す。
  - 許容値（特異値の打ち切り）は、観測の SNR が 1 になる周波数で決める: |H(f)|² S(f) = N
    （S は正解のパワースペクトルのリング平均、N は雑音（量子化を含む）のパワー）。f_c より高い周波数が零空間。
  - 指標は画像の端 8 画素を除いて計算し、[0,255] 尺度の RMS で示す。
  - 零空間の誤差は「足した成分」と「足りない成分」に分けて示す: x̂_N = a g_N + r（r ⟂ g_N）として、
    足した（正解と無関係な）成分 ‖r‖²/‖g_N‖²、足りない成分 (1 − a)²。前者が「ありもしない構造」に当たる。
  - 条件付き DDPM はシード 0 と 1 の零空間の成分の差 /√2 の RMS（乱数で決まる零空間の成分）も測る。
  - 参考に、打ち切った擬似逆行列（事前知識を使わない復元）も並べる。定義より零空間のハルシネーションは 0。

手順:
  --generate: 各方法の復元画像を runs/20261017_hallucination_outputs/<セット>/<方法>/<名前>.png に保存（約 50 分）
  --analyze:  保存した画像から指標を計算（results/hallucination_map/result.json）
  --report:   表（results/hallucination_map_2026-10-17.md、paper/journal/tables/hallucination_null.csv）、
              Excel のグラフ（figures/journal/hallucination_null.xlsx → _bar.{pdf,png,tif}）、
              分布図（figures/journal/hallucination_maps.{pdf,png,tif}、画像を並べた図なので matplotlib）
  --smoke: 各セット 3 枚で全部を通す（出力は *_smoke）
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hallucination_compare", ROOT / "experiments/2026-10-17_hallucination_compare.py"
)
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)
tc = hc.tc

SIGMA = 2.0
# セット → 観測の雑音の標準偏差（[-1,1] 尺度）。EDD2020 386 枚は M1/ablation_study/blur_make_ab.py の noise_level
NOISE = {
    "EDD2020 386 枚": 0.02,  # derived/edd_sigma2.0_noise0.02（2026-10-18 から）
    "雑音 0.0（97 枚）": 0.0,
    "雑音 0.05（97 枚）": 0.05,
    "雑音 0.1（97 枚）": 0.1,
}
METHODS = {**hc.METHODS, "tpi": "打ち切った擬似逆行列（事前知識なし）"}
EN = {**hc.EN, "tpi": "Truncated pseudoinverse"}
SHEET = {
    "EDD2020 386 枚": "edd386",
    "雑音 0.0（97 枚）": "noise000",
    "雑音 0.05（97 枚）": "noise005",
    "雑音 0.1（97 枚）": "noise010",
}
SEED1 = {"ddpm5": "ddpm5_seed1", "ddpm50": "ddpm50_seed1"}
BORDER = 8
N = 100
SCALE = 127.5  # [-1,1] → [0,255] の RMS


def out_root(smoke: bool) -> Path:
    # 学習し直した重み（研究メモ §37）の復元画像は別のフォルダに保存する
    base = (
        "runs/20261018_hallucination_outputs_trainsplit"
        if tc.TRAIN_SPLIT
        else "runs/20261017_hallucination_outputs"
    )
    return ROOT / (base + ("_smoke" if smoke else ""))


def set_dir(name: str) -> str:
    return name.split("（")[0].replace(" ", "_")


# ---------------------------------------------------------------- 1. 復元画像の保存
def generate(dev: str, smoke: bool, only_main: bool = False) -> None:
    r = hc.Restorers(dev)
    root = out_root(smoke)
    (root).mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps(r.meta, ensure_ascii=False), encoding="utf-8")
    for sname, paths in hc.test_sets():
        if only_main and sname != hc.MAIN:
            continue
        for p in paths[: 3 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            out, alt = r.run(y)
            for s, img in alt.items():
                out[f"ddpm{s}_seed1"] = img
            for k, img in out.items():
                d = root / set_dir(sname) / k
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.asarray(img, dtype=np.uint8)).save(d / f"{p.stem}.png")
        print(f"  {sname} 完了", flush=True)


# ---------------------------------------------------------------- 2. 射影
_f = np.fft.fftfreq(2 * N)
FREQ = np.sqrt(_f[:, None] ** 2 + _f[None, :] ** 2)
H = np.exp(-2 * np.pi**2 * SIGMA**2 * FREQ**2)


def extend(x: np.ndarray) -> np.ndarray:
    """鏡像で 2N×2N に広げる（周期境界にしたときの境界の不連続をなくす）。"""
    top = np.concatenate([x, x[:, ::-1]], axis=1)
    return np.concatenate([top, top[::-1, :]], axis=0)


def project(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(extend(x)) * mask).real[:N, :N]


def tpi(y: np.ndarray, meas: np.ndarray) -> np.ndarray:
    """打ち切った擬似逆行列の解 H_P⁺ y（測定空間の周波数だけ 1/H で戻す）。"""
    Y = np.fft.fft2(extend(y))
    return np.fft.ifft2(np.where(meas, Y / H, 0)).real[:N, :N]


def cutoff(gts: list[np.ndarray], noise: float) -> float:
    """観測の SNR（|H|² S / N）が 1 を下回る最小の周波数（周期/画素）。"""
    rings = np.minimum(np.round(FREQ * 2 * N).astype(int), N)
    s = np.zeros(N + 1)
    for g in gts:
        p = np.abs(np.fft.fft2(extend(g - g.mean()))) ** 2
        s += np.bincount(rings.ravel(), weights=p.ravel(), minlength=N + 1)
    s /= len(gts) * np.bincount(rings.ravel(), minlength=N + 1)
    npow = (noise**2 + QUANTIZATION_STD**2) * (2 * N) ** 2
    hr = np.exp(-2 * np.pi**2 * SIGMA**2 * (np.arange(N + 1) / (2 * N)) ** 2)
    below = np.nonzero(hr[1:] ** 2 * s[1:] < npow)[0] + 1  # 0 番目（直流）は平均を引いたので除く
    return float(below[0] / (2 * N)) if len(below) else 0.5


def to_f(img: Image.Image | np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64) / 127.5 - 1.0


def inner(a: np.ndarray) -> np.ndarray:
    return a[BORDER:-BORDER, BORDER:-BORDER]


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(inner(a) ** 2)) * SCALE)


def null_hm(xn: np.ndarray, gn: np.ndarray) -> np.ndarray:
    """零空間のハルシネーションの分布図 1(x̂_N) ⊙ (x̂_N − g_N)（式 21）。"""
    return np.where(np.abs(xn) > 1e-9, xn - gn, 0.0)


# ---------------------------------------------------------------- 3. 指標
def analyze(smoke: bool) -> dict:
    root = out_root(smoke)
    res: dict = {"meta": json.loads((root / "meta.json").read_text(encoding="utf-8")), "sets": {}}
    for sname, paths in hc.test_sets():
        paths = paths[: 3 if smoke else None]
        gts = {p.stem: to_f(load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))) for p in paths}
        fc = cutoff(list(gts.values()), NOISE[sname])
        meas = FREQ <= fc
        null = ~meas
        rec: dict = {k: [] for k in METHODS}
        for p in paths:
            g = gts[p.stem]
            y = to_f(Image.open(p).convert("L").resize((100, 100), Image.BILINEAR))
            x_tp = tpi(y, meas)
            gn = project(g, null)
            imgs = {
                k: to_f(Image.open(root / set_dir(sname) / k / f"{p.stem}.png"))
                for k in METHODS
                if k != "tpi"
            }
            imgs["tpi"] = x_tp
            for k, x in imgs.items():
                xn = project(x, null)
                hm = null_hm(xn, gn)
                gi, xi = inner(gn).ravel(), inner(xn).ravel()
                a = float(gi @ xi / (gi @ gi))
                added = float(np.sum((xi - a * gi) ** 2) / (gi @ gi))
                row = {
                    "null_hm_rms": rms(hm),
                    "meas_hm_rms": rms(project(x, meas) - x_tp),
                    "added": added,
                    "missing": (1 - a) ** 2,
                    "null_rms_ratio": float(np.sqrt(xi @ xi / (gi @ gi))),
                }
                if k in SEED1:
                    x1 = to_f(Image.open(root / set_dir(sname) / SEED1[k] / f"{p.stem}.png"))
                    row["seed_null_rms"] = rms((xn - project(x1, null)) / math.sqrt(2))
                rec[k].append(row)
        res["sets"][sname] = {
            "cutoff": fc,
            "noise": NOISE[sname],
            "n": len(paths),
            "mean": {
                k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in rec.items()
            },
        }
        print(f"  {sname} 完了（f_c = {fc:.3f} 周期/画素、周期 {1 / fc:.1f} px）", flush=True)
    return res


# ---------------------------------------------------------------- 4. 表・図
def report(smoke: bool) -> None:
    sfx = "_smoke" if smoke else ""
    r = json.loads(
        (ROOT / f"results/hallucination_map/result{sfx}.json").read_text(encoding="utf-8")
    )
    L = [
        "# Bhadra らの定義によるハルシネーションの評価（2026-10-17）",
        "",
        "スクリプト: `experiments/2026-10-17_hallucination_map.py`（定義と当てはめ方は先頭の docstring）。"
        "Bhadra et al., IEEE TMI 40(11):3249–3260, 2021（arXiv:2012.00646）の式 (11)(12)(17)(21)。",
        "",
        "- 一般化した零空間 = 観測の SNR が 1 を下回る周波数（f > f_c、σ=2.0 のガウシアンボケ）。",
        "- **零空間のハルシネーション**（式 21、[0,255] の RMS）: 観測からは決まらない成分の、正解からのずれ。",
        "  内訳: 足した成分（正解と無関係、‖r‖²/‖g_N‖²）と、足りない成分（(1−a)²）。どちらも正解の零空間の成分のパワーに対する比。",
        "- **測定空間のハルシネーション**（式 17、RMS）: 観測から安定に決まる成分の、打ち切った擬似逆行列の解からのずれ。",
        "- DDPM の「乱数で決まる零空間の成分」: シード 0 と 1 の零空間の成分の差 /√2 の RMS。",
        "",
    ]
    rows = []
    for sname, s in r["sets"].items():
        L += [
            f"## {sname}（{s['n']} 枚、雑音 {s['noise']}、f_c = {s['cutoff']:.3f} 周期/画素 = 周期 {1 / s['cutoff']:.1f} px）",
            "",
            "| 方法 | 零空間 HM の RMS | 足した成分 | 足りない成分 | 零空間の成分の大きさ（正解比） | 乱数で決まる零空間の成分 RMS | 測定空間 HM の RMS |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, name in METHODS.items():
            m = s["mean"][k]
            seed = f"{m['seed_null_rms']:.2f}" if "seed_null_rms" in m else "0（決定的）"
            L.append(
                f"| {name} | {m['null_hm_rms']:.2f} | {m['added']:.3f} | {m['missing']:.3f} | "
                f"{m['null_rms_ratio']:.2f} | {seed} | {m['meas_hm_rms']:.2f} |"
            )
            rows.append(
                {
                    "test": sname,
                    "method": EN[k],
                    "cutoff": f"{s['cutoff']:.3f}",
                    "null_hm_rms": f"{m['null_hm_rms']:.2f}",
                    "added": f"{m['added']:.3f}",
                    "missing": f"{m['missing']:.3f}",
                    "null_rms_ratio": f"{m['null_rms_ratio']:.2f}",
                    "seed_null_rms": f"{m.get('seed_null_rms', 0.0):.2f}",
                    "meas_hm_rms": f"{m['meas_hm_rms']:.2f}",
                }
            )
        L.append("")
    report_path = ROOT / f"results/hallucination_map_2026-10-17{sfx}.md"
    report_path.write_text("\n".join(L), encoding="utf-8")
    print("✅", report_path)
    csv_path = ROOT / f"paper/journal/tables/hallucination_null{sfx}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("✅", csv_path)
    bar_chart(r, sfx)
    maps_figure(smoke, sfx)


def bar_chart(r: dict, sfx: str) -> None:
    """零空間のハルシネーションの内訳（足した成分・足りない成分）の積み上げ棒グラフ（Excel）。"""
    import xlsxwriter

    from deblur.excel_chart import BORDER as CBORDER
    from deblur.excel_chart import GRID, MM, OFFICE_COLORS, PX_PER_PT, STYLES, TEXT

    sets = list(r["sets"])
    keys = [k for k in METHODS if k != "tpi"]
    path = ROOT / f"figures/journal/hallucination_null{sfx}.xlsx"
    wb = xlsxwriter.Workbook(str(path))
    ws = wb.add_worksheet("data")
    ws.write_row(0, 0, ["test", "method", "added", "missing", "seed_null_rms", "null_hm_rms"])
    row = 1
    for s in sets:
        for k in keys:
            m = r["sets"][s]["mean"][k]
            ws.write_row(
                row,
                0,
                [s, EN[k], m["added"], m["missing"], m.get("seed_null_rms", 0.0), m["null_hm_rms"]],
            )
            row += 1
    st = STYLES["journal"]

    def font(size: float, bold: bool = False) -> dict:
        return {"name": st["font"], "size": size, "bold": bold, "color": TEXT}

    sheets = []
    for i, s in enumerate(sets):
        first, last = 1 + i * len(keys), (i + 1) * len(keys)
        ch = wb.add_chart({"type": "bar", "subtype": "stacked"})
        for col, name, color in (
            (2, "Added (uncorrelated with ground truth)", OFFICE_COLORS[1]),
            (3, "Missing", OFFICE_COLORS[0]),
        ):
            ch.add_series(
                {
                    "name": name,
                    "categories": ["data", first, 1, last, 1],
                    "values": ["data", first, col, last, col],
                    "fill": {"color": color},
                    "border": {"none": True},
                    "gap": 60,
                }
            )
        ch.set_x_axis(
            {
                "name": "Null-space error ratio",
                "name_font": font(st["title"], True),
                "num_font": font(st["tick"]),
                "major_gridlines": {"visible": True, "line": {"color": GRID, "width": 0.75}},
                "line": {"none": True},
                "num_format": "0.0",
            }
        )
        ch.set_y_axis(
            {
                "num_font": font(st["tick"]),
                "reverse": True,
                "crossing": "max",  # 項目を上から並べたときに数値の軸を下に置く
                "line": {"color": "#BFBFBF"},
                "major_tick_mark": "none",
            }
        )
        ch.set_legend({"position": "bottom", "font": font(st["legend"])})
        ch.set_title({"none": True})
        ch.set_chartarea({"border": {"color": CBORDER, "width": 0.75}})
        ch.set_size({"width": 84 * MM * PX_PER_PT, "height": 62 * MM * PX_PER_PT})
        name = "bar_" + SHEET[s]
        wb.add_worksheet(name).insert_chart(0, 0, ch, {"object_position": 3})
        sheets.append(name)
    wb.close()
    from deblur.excel_chart import export_charts

    for f in export_charts(path, sheets):
        print("✅", f)


def maps_figure(smoke: bool, sfx: str) -> None:
    """例の画像で、復元画像と零空間のハルシネーションの分布図を並べる（画像の図なので matplotlib）。"""
    import matplotlib.pyplot as plt

    from deblur.plotting import JOURNAL_FIG_WIDTH, apply_paper_style, save_figure

    apply_paper_style("journal")
    root = out_root(smoke)
    sname = "雑音 0.05（97 枚）"
    paths = dict(hc.test_sets())[sname][: 3 if smoke else None]
    examples = paths[:2]  # 選り好みを避けるため一覧の先頭の 2 枚
    gts = [to_f(load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))) for p in paths]
    fc = cutoff(gts, NOISE[sname])
    null = FREQ > fc
    cols = [
        ("gt", "Ground truth"),
        ("input", "Blurry input"),
        ("nafnet", "NAFNet"),
        ("restormer", "Restormer"),
        ("ddpm50", "DDPM (50)"),
        ("ddpm50_seed1", "DDPM (50)\nseed 1"),
        ("unet_v2", "Proposed\n(TransUNet)"),
        ("tcnaf_indep", "Proposed\n(NAFNet)"),
    ]
    fig, axes = plt.subplots(
        2 * len(examples),
        len(cols),
        figsize=(
            JOURNAL_FIG_WIDTH["double"],
            JOURNAL_FIG_WIDTH["double"] / len(cols) * 2 * len(examples) + 0.5,
        ),
    )
    lim = 40.0  # 分布図の色の範囲 [0,255] 尺度
    for i, p in enumerate(examples):
        g = to_f(load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100)))
        gn = project(g, null)
        for j, (k, title) in enumerate(cols):
            if k == "gt":
                x = g
            elif k == "input":
                x = to_f(Image.open(p).convert("L").resize((100, 100), Image.BILINEAR))
            else:
                x = to_f(Image.open(root / set_dir(sname) / k / f"{p.stem}.png"))
            ax_i, ax_m = axes[2 * i, j], axes[2 * i + 1, j]
            ax_i.imshow(x, cmap="gray", vmin=-1, vmax=1)
            hm = null_hm(project(x, null), gn) * SCALE
            if k in ("gt", "input"):
                ax_m.axis("off")
                if k == "gt":
                    ax_m.text(
                        0.5,
                        0.5,
                        "Null-space\nhallucination\nmap",
                        ha="center",
                        va="center",
                        fontsize=8,
                        transform=ax_m.transAxes,
                    )
            else:
                im = ax_m.imshow(hm, cmap="RdBu_r", vmin=-lim, vmax=lim)
                ax_m.set_xticks([])
                ax_m.set_yticks([])
                ax_m.text(
                    2,
                    97,
                    f"{rms(hm / SCALE):.1f}",
                    fontsize=8,
                    va="bottom",
                    bbox={"fc": "white", "ec": "none", "pad": 0.5},
                )
            ax_i.set_xticks([])
            ax_i.set_yticks([])
            if i == 0:
                ax_i.set_title(title, fontsize=8)
        axes[2 * i, 0].set_ylabel("Image", fontsize=8)
    # 配置は journal スタイルの constrained layout に任せる（カラーバーも全体の右に置かれる）
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01).set_label("Error (0–255 scale)", fontsize=8)
    for f in save_figure(
        fig, ROOT / f"figures/journal/hallucination_maps{sfx}", artwork="combination"
    ):
        print("✅", f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--only-main", action="store_true", help="--generate を主なテスト集合だけにする"
    )
    a = ap.parse_args()
    if a.generate:
        set_seed(42, True)
        torch.cuda.set_per_process_memory_fraction(0.3)
        generate("cuda", a.smoke, a.only_main)
    if a.analyze:
        res = analyze(a.smoke)
        out = ROOT / f"results/hallucination_map/result{'_smoke' if a.smoke else ''}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("✅", out)
    if a.report:
        report(a.smoke)


if __name__ == "__main__":
    main()
