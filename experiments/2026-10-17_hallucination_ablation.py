"""ハルシネーションの切り分けと、見た目をそろえた DDPM との比較（2026-10-17、研究メモ §33）。

背景（§32）: Bhadra らの定義で、提案手法は条件付き DDPM 50 ステップより「正解と無関係な成分」を足さなかった。
「Cold Diffusion は無関係なハルシネーションを生みにくい」と書けるかを、次の 2 つで確かめる。
  1. 切り分け: 提案手法の要素を外したもの（予測ネットワークを 1 回だけ使う・RL-DC なし λ=1（元の Cold Diffusion の
     更新式、Algorithm 2）・RL-DC なし 適応 λ・最終版）を同じ指標で測り、どの要素で増減するかを見る。
     t̂・σ̂ はどれも推定ネットワークの値（最終版と同じ）。
  2. DDPM のステップ数を 5・10・20・30・50 と振り、「LPIPS と足した成分」の曲線を作る。
     提案手法がこの曲線より下にあれば、同じ見た目なら DDPM より無関係な成分が少ないと言える。

指標・テスト集合・零空間の取り方は experiments/2026-10-17_hallucination_map.py と同じ。
復元画像は §32 と同じ場所（runs/20261017_hallucination_outputs/<セット>/<方法>/）に、新しい方法の名前で足す。
PSNR・LPIPS は保存した PNG から計算する（§32 の方法も同じ PNG から計算し直す）。

実行:
  python experiments/2026-10-17_hallucination_ablation.py --generate --analyze --report
  --smoke: 各セット 3 枚（出力は *_smoke。§32 の smoke の復元画像が必要なので、無ければ先に作る）
出力: results/hallucination_ablation/result.json、results/hallucination_ablation_2026-10-17.md、
      paper/journal/tables/hallucination_ablation.csv、
      figures/journal/hallucination_tradeoff.xlsx → hallucination_tradeoff_<セット>.{pdf,png,tif}（Excel の散布図）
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

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hallucination_map", ROOT / "experiments/2026-10-17_hallucination_map.py"
)
hm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hm)
hc, tc = hm.hc, hm.tc
nf, cd, ri = hc.nf, hc.cd, hc.ri

DDPM_EXTRA = (10, 20, 30)
DDPM_ALL = (5, 10, 20, 30, 50)
PRED = {"unet_v2": "改良 TransUNet", "tcnaf_indep": "時刻条件付き NAFNet"}
PRED_EN = {"unet_v2": "TransUNet", "tcnaf_indep": "NAFNet"}
ABL = {
    "1step": ("予測を 1 回だけ（反復なし）", "single prediction"),
    "cold": ("RL-DC なし・λ=1（元の Cold Diffusion）", "Cold Diffusion (λ=1)"),
    "cold_lam": ("RL-DC なし・適応 λ", "+ adaptive λ"),
}


def methods() -> dict[str, tuple[str, str]]:
    """方法のキー → （日本語名、英語名）。表の並び順。"""
    m = {k: (hc.METHODS[k], hc.EN[k]) for k in ("nafnet", "restormer")}
    for s in DDPM_ALL:
        m[f"ddpm{s}"] = (f"条件付き DDPM {s} ステップ", f"Cond. DDPM ({s} steps)")
    for k in PRED:
        for a, (ja, en) in ABL.items():
            m[f"{k}_{a}"] = (f"{PRED[k]}: {ja}", f"{PRED_EN[k]}: {en}")
        m[k] = (f"{PRED[k]}: 最終版（提案）", f"Proposed ({PRED_EN[k]})")
    return m


# ---------------------------------------------------------------- 1. 復元画像の保存
@torch.no_grad()
def generate(dev: str, smoke: bool, only_main: bool = False) -> None:
    r = hc.Restorers(dev)
    root = hm.out_root(smoke)
    for sname, paths in hc.test_sets():
        if only_main and sname != hc.MAIN:
            continue
        for p in paths[: 3 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            out: dict = {}
            for s in DDPM_EXTRA:
                out[f"ddpm{s}"] = to_uint8(r.dd.sample(r.ddpm, y, s, cd.gen(0))[0])
                out[f"ddpm{s}_seed1"] = to_uint8(r.dd.sample(r.ddpm, y, s, cd.gen(1))[0])
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat = int(t_hat[0])
            s_tot = math.sqrt(float(n_hat[0]) ** 2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            for k in PRED:
                model = r.models[k][0]
                t = torch.full((1,), t_hat, dtype=torch.long, device=dev)
                x0 = model(y, t)
                # ri.restore と同じ動的クリッピング
                sc = torch.quantile(x0.abs().view(1, -1), 0.99, dim=1, keepdim=True)[0]
                sc = torch.clamp(sc, min=1.0).view(-1, 1, 1, 1)
                out[f"{k}_1step"] = to_uint8((torch.clamp(x0, -sc, sc) / sc)[0])
                x, _ = ri.restore(model, r.d, y, t_hat, s_tot, 1.0, "RL-DC なし")
                out[f"{k}_cold"] = to_uint8(x[0])
                x, _ = ri.restore(model, r.d, y, t_hat, s_tot, lam, "RL-DC なし")
                out[f"{k}_cold_lam"] = to_uint8(x[0])
            for k, img in out.items():
                d = root / hm.set_dir(sname) / k
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.asarray(img, dtype=np.uint8)).save(d / f"{p.stem}.png")
        print(f"  {sname} 完了", flush=True)


# ---------------------------------------------------------------- 2. 指標
def analyze(dev: str, smoke: bool) -> dict:
    root = hm.out_root(smoke)
    sc = tc.Scorer(dev, border=8)  # 端 8 画素を除く（研究メモ §35）
    keys = list(methods())
    seed1 = {f"ddpm{s}": f"ddpm{s}_seed1" for s in DDPM_ALL}
    res: dict = {"sets": {}}
    for sname, paths in hc.test_sets():
        paths = paths[: 3 if smoke else None]
        gts = {p.stem: load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100)) for p in paths}
        gf = {s: hm.to_f(g) for s, g in gts.items()}
        fc = hm.cutoff(list(gf.values()), hm.NOISE[sname])
        null = hm.FREQ > fc
        rec: dict = {k: [] for k in keys}
        for p in paths:
            g = gf[p.stem]
            gn = hm.project(g, null)
            gi = hm.inner(gn).ravel()
            for k in keys:
                img = np.asarray(Image.open(root / hm.set_dir(sname) / k / f"{p.stem}.png"))
                sc.add((sname, k), gts[p.stem], img)
                x = hm.to_f(img)
                xn = hm.project(x, null)
                xi = hm.inner(xn).ravel()
                a = float(gi @ xi / (gi @ gi))
                row = {
                    "null_hm_rms": hm.rms(hm.null_hm(xn, gn)),
                    "added": float(np.sum((xi - a * gi) ** 2) / (gi @ gi)),
                    "missing": (1 - a) ** 2,
                }
                if k in seed1:
                    x1 = hm.to_f(Image.open(root / hm.set_dir(sname) / seed1[k] / f"{p.stem}.png"))
                    row["seed_null_rms"] = hm.rms((xn - hm.project(x1, null)) / math.sqrt(2))
                rec[k].append(row)
        res["sets"][sname] = {
            "cutoff": fc,
            "n": len(paths),
            "mean": {
                k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in rec.items()
            },
        }
        print(f"  {sname} 完了", flush=True)
    for (s, k), v in sc.means().items():
        res["sets"][s]["mean"][k] |= {"psnr": v[0], "ssim": v[1], "lpips": v[2]}
    return res


# ---------------------------------------------------------------- 3. 表・図
def report(smoke: bool) -> None:
    sfx = "_smoke" if smoke else ""
    r = json.loads(
        (ROOT / f"results/hallucination_ablation/result{sfx}.json").read_text(encoding="utf-8")
    )
    ms = methods()
    L = [
        "# ハルシネーションの切り分けと、見た目をそろえた DDPM との比較（2026-10-17）",
        "",
        "スクリプト: `experiments/2026-10-17_hallucination_ablation.py`。指標は §32"
        "（`results/hallucination_map_2026-10-17.md`）と同じ Bhadra らの定義: 足した成分 = 正解の零空間の成分と"
        "無関係な成分のパワー比、足りない成分 = (1−a)²。乱数で決まる成分は DDPM のシード 0 と 1 の差 /√2 の RMS。",
        "提案手法の各段階の t̂・σ̂ は推定ネットワークの値。",
        "",
    ]
    rows = []
    for sname, s in r["sets"].items():
        L += [
            f"## {sname}（{s['n']} 枚、f_c = {s['cutoff']:.3f} 周期/画素）",
            "",
            "| 方法 | PSNR | LPIPS | 足した成分 | 足りない成分 | 零空間 HM の RMS | 乱数で決まる成分 RMS |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, (ja, en) in ms.items():
            m = s["mean"][k]
            seed = f"{m['seed_null_rms']:.2f}" if "seed_null_rms" in m else "0"
            L.append(
                f"| {ja} | {m['psnr']:.2f} | {m['lpips']:.4f} | {m['added']:.3f} | "
                f"{m['missing']:.3f} | {m['null_hm_rms']:.2f} | {seed} |"
            )
            rows.append(
                {
                    "test": sname,
                    "method": en,
                    "psnr": f"{m['psnr']:.2f}",
                    "lpips": f"{m['lpips']:.4f}",
                    "added": f"{m['added']:.3f}",
                    "missing": f"{m['missing']:.3f}",
                    "null_hm_rms": f"{m['null_hm_rms']:.2f}",
                    "seed_null_rms": f"{m.get('seed_null_rms', 0.0):.2f}",
                }
            )
        L.append("")
    path = ROOT / f"results/hallucination_ablation_2026-10-17{sfx}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print("✅", path)
    csv_path = ROOT / f"paper/journal/tables/hallucination_ablation{sfx}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("✅", csv_path)
    tradeoff_chart(r, sfx)


def tradeoff_chart(r: dict, sfx: str) -> None:
    """LPIPS（横）と足した成分（縦）の散布図（Excel）。DDPM はステップ数の順に線で結ぶ。

    系列ごとに x が違うので、データのシートは 1 行 1 点にし、その系列の列にだけ値を書く（他は空欄 = 描かない）。
    """
    from deblur.excel_chart import OFFICE_COLORS, ChartBook, Series

    # 提案手法の段階は線で結ぶと折り返して読みにくいので、段階ごとの系列（2 つの予測ネットワークの 2 点）にする
    # マーカーは系列ごとに形か塗りを変える（投稿規定: 色だけでなく模様でも区別する、2026-10-23）。
    # 適応 λ（白抜きの三角）→ 提案（塗りつぶしの三角）は、RL-DC を足しただけの関係なので同じ形にする
    groups = [
        (
            "Cond. DDPM (5–50 steps)",
            [f"ddpm{s}" for s in DDPM_ALL],
            True,
            "circle",
            False,
        ),
        ("Direct regression", ["nafnet", "restormer"], False, "square", False),
        ("Single prediction", [f"{k}_1step" for k in PRED], False, "x", False),
        ("Cold Diffusion, λ = 1", [f"{k}_cold" for k in PRED], False, "diamond", False),
        ("Cold Diffusion, adaptive λ", [f"{k}_cold_lam" for k in PRED], False, "triangle", True),
        ("Proposed", list(PRED), False, "triangle", False),
    ]
    book = ChartBook(ROOT / f"figures/journal/hallucination_tradeoff{sfx}.xlsx", style="journal")
    colors = [OFFICE_COLORS[i] for i in (1, 3, 5, 2, 4, 0)]
    for sname, s in r["sets"].items():
        data = f"data_{hm.SHEET[sname]}"
        header = ["method", "lpips", *(g[0] for g in groups)]
        rows = []
        for gi, (_, keys, *_) in enumerate(groups):
            for k in keys:
                m = s["mean"][k]
                row: list = [methods()[k][1], m["lpips"]] + [""] * len(groups)
                row[2 + gi] = m["added"]
                rows.append(row)
        book.add_data(data, header, rows)
        # 軸はデータの範囲に詰める（左上に固まる提案手法・Cold Diffusion の点を見分けやすくする、2026-11-07）
        xs = [row[1] for row in rows]
        ys = [v for row in rows for v in row[2:] if v != ""]
        lo = math.floor((min(xs) - 0.01) / 0.02) * 0.02
        hi = math.ceil((max(xs) + 0.005) / 0.02) * 0.02
        ylo = math.floor((min(ys) - 0.03) / 0.1) * 0.1
        yhi = math.ceil((max(ys) + 0.03) / 0.1) * 0.1
        series = [
            Series(name, 2 + i, color=colors[i], marker=mk, line=ln, hollow=hol)
            for i, (name, _, ln, mk, hol) in enumerate(groups)
        ]
        book.line_chart(
            hm.SHEET[sname],
            data,
            x_col=1,
            series=series,
            x_title="LPIPS",
            y_title="Added null-space content",
            # 凡例は a・b の下に 1 つだけ置く（legend シート、2026-11-07）
            height_mm=72,
            x_range=(round(lo, 2), round(hi, 2), 0.02),
            y_range=(round(ylo, 1), round(yhi, 1), 0.1),
            x_fmt="0.00",
            y_fmt="0.0",
            legend=None,
            plot_layout={"x": 0.15, "y": 0.05, "width": 0.80, "height": 0.72},
        )
    # 凡例の名前は短くし（1 行に 3 つ入れる）、中身（NAFNet・Restormer、ステップ数など）は本文の図の説明文に書く（2026-11-07）
    book.legend_chart("legend", data, series, width_mm=170, height_mm=12)
    book.close()
    for f in book.export():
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
    set_seed(42, True)
    if a.generate:
        torch.cuda.set_per_process_memory_fraction(0.3)
        generate("cuda", a.smoke, a.only_main)
    if a.analyze:
        res = analyze("cuda", a.smoke)
        out = ROOT / f"results/hallucination_ablation/result{'_smoke' if a.smoke else ''}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("✅", out)
    if a.report:
        report(a.smoke)


if __name__ == "__main__":
    main()
