"""最終的な提案手法の雑音への頑健性（2026-10-16）。

背景: 修論 7.4.6 項の雑音の強さごとの表は 7 章の版（元の TransUNet、E3-3 の推定、MAD、α=0.5）で出したもので、
最終的な提案手法（8.12 節）では雑音 0.05 の 1 条件しか測っていなかった。ジャーナルで「雑音に強い」と書くため、
最終版で雑音の強さを変えて評価し直す。

テスト: EDD2020 のうち splits/edd_sweep.txt の 97 枚（7.4 節と同じ画像）、ボケ σ=2.0、
  雑音 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1（[-1,1] 尺度。0.07・0.1 は学習の範囲 U(0, 0.05) の外）。
  0.04・0.07・0.1 は deblur.degrade で同じ手順で作った（既存の 0.05 を作り直すと画素単位で一致することを確認済み）。
方法:
  - ボケ入力
  - NAFNet・Restormer（直接回帰、ボケと独立な雑音で学習。8.1 節）
  - 改良 TransUNet・時刻条件付き NAFNet の 5 ステップ（t̂・σ̂ は推定ネットワーク）について
      RL-DC なし・λ=1（Algorithm 2）／RL-DC なし・適応 λ／最終版（適応 λ＋適応的な RL-DC: σ̂_b ≥ s0 で α=0.1、
      最後のステップは外す。s0 は改良 TransUNet 1.0、時刻条件付き NAFNet 1.25。研究メモ §23）
画像ごとに PSNR・SSIM・LPIPS と、推定した σ̂_b・雑音・λ・RL-DC を使ったかを記録する。

実行:
  python experiments/2026-10-16_noise_final.py           （評価、約 15 分）
  python experiments/2026-10-16_noise_final.py --smoke   （各雑音 2 枚）
  python experiments/2026-10-16_noise_final.py --report
出力: results/noise_final/rows.json、results/noise_final_2026-10-16.md、
      paper/journal/tables/noise_robustness.csv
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rldc_improve", ROOT / "experiments/2026-10-09_rldc_improve.py"
)
ri = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ri)
tc = ri.tc

OUT_DIR = ROOT / "results/noise_final"
REPORT = ROOT / "results/noise_final_2026-10-16.md"
CSV_OUT = ROOT / "paper/journal/tables/noise_robustness.csv"
NOISES = ("0.0", "0.01", "0.02", "0.03", "0.04", "0.05", "0.07", "0.1")
TRAIN_MAX_NOISE = 0.05
ALPHA = 0.1
S0 = {"unet_v2": 1.0, "tcnaf_indep": 1.25}  # 研究メモ §23 で val から選んだ閾値
DIRECT = ("nafnet", "restormer")
ALPHAS = dict.fromkeys(S0, ALPHA)  # 予測ネットワークごとの α
# 学習し直した重み（DEBLUR_TRAIN_SPLIT=1、研究メモ §37）では、検証用で選び直した τ_n・α・s0
# （experiments/2026-10-18_reselect_hparams.py の結果）を使う
if tc.TRAIN_SPLIT:
    _sel = json.loads((ROOT / "results/reselect_hparams/result.json").read_text(encoding="utf-8"))
    ri.TAU = _sel["tau_selected"]
    ALPHAS = {k: v[0] for k, v in _sel["rldc_selected"].items()}
    S0 = {k: v[1] for k, v in _sel["rldc_selected"].items()}
for _a in set(ALPHAS.values()):
    ri.VARIANTS[f"最後は外す（α={_a}）"] = ("skip_last", _a, 0.0)


def files_of(noise: str) -> list[Path]:
    return read_file_list(
        ROOT / f"derived/edd_sigma2.0_noise{noise}", ROOT / "splits/edd_sweep.txt"
    )


def method_names() -> list[str]:
    out = ["ボケ入力", *(tc.MODELS[k][0] for k in DIRECT)]
    for k in S0:
        out += [f"{k}|RL-DC なし・λ=1", f"{k}|RL-DC なし・適応 λ", f"{k}|最終版"]
    return out


@torch.no_grad()
def evaluate(dev: str, per_set: int | None) -> list[dict]:
    """画像ごとの記録（雑音・ファイル名・方法ごとの [PSNR, SSIM, LPIPS]・推定値）。"""
    sc = tc.Scorer(dev, border=8)  # 端 8 画素を除く（研究メモ §35）
    d = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)
    est_run = tc.find_run("estimator")
    est = build_model("estimator").to(dev).eval()
    est.load_state_dict(
        torch.load(est_run / "checkpoints/last.pt", map_location=dev, weights_only=True)
    )
    models = {k: tc.load_model(k, dev) for k in (*DIRECT, *S0)}
    rows: list[dict] = []

    def score(gt, img) -> list[float]:
        sc.acc.clear()
        sc.add("x", gt, img)
        return [sc.acc["x"][i][0] for i in range(3)]

    for noise in NOISES:
        paths = files_of(noise)
        for p in paths[:per_set] if per_set else paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n_hat = est.estimate(y, tc.T)
            t_hat = int(t_hat[0])
            n = float(n_hat[0])
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            sig = float(d.sigmas[t_hat])
            row = {
                "noise": noise,
                "stem": p.stem,
                "sigma_hat": sig,
                "noise_hat": n,
                "lambda": float(lam.view(-1)[0]),
                "m": {"ボケ入力": score(gt, to_uint8(y[0]))},
                "rl_on": {},
            }
            for k in DIRECT:
                row["m"][tc.MODELS[k][0]] = score(gt, to_uint8(models[k][0](y)[0]))
            for k, s0 in S0.items():
                model = models[k][0]
                none1, _ = ri.restore(model, d, y, t_hat, s_tot, 1.0, "RL-DC なし")
                none_a, _ = ri.restore(model, d, y, t_hat, s_tot, lam, "RL-DC なし")
                on = sig >= s0
                if on:
                    final, _ = ri.restore(
                        model, d, y, t_hat, s_tot, lam, f"最後は外す（α={ALPHAS[k]}）"
                    )
                else:
                    final = none_a
                row["m"][f"{k}|RL-DC なし・λ=1"] = score(gt, to_uint8(none1[0]))
                row["m"][f"{k}|RL-DC なし・適応 λ"] = score(gt, to_uint8(none_a[0]))
                row["m"][f"{k}|最終版"] = score(gt, to_uint8(final[0]))
                row["rl_on"][k] = on
            rows.append(row)
        print(f"雑音 {noise} 完了（{len(rows)} 枚）", flush=True)
    meta = {"estimator": est_run.name, "models": {k: v[2] for k, v in models.items()}}
    return [{"meta": meta}, *rows]


def label(m: str) -> str:
    if "|" not in m:
        return m
    k, v = m.split("|")
    return f"{tc.MODELS[k][0].split('（')[0].split('＋')[0]}: {v}"


def report() -> None:
    data = json.loads((OUT_DIR / "rows.json").read_text(encoding="utf-8"))
    meta, rows = data[0]["meta"], data[1:]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["noise"], []).append(r)
    methods = method_names()
    L = [
        "# 最終的な提案手法の雑音への頑健性（2026-10-16）",
        "",
        "スクリプト: `experiments/2026-10-16_noise_final.py`。EDD2020 の 97 枚（`splits/edd_sweep.txt`）、"
        "ボケ σ=2.0、雑音は [-1,1] 尺度の標準偏差（学習は U(0, 0.05)。**0.07・0.1 は学習の範囲外**）。"
        f"5 ステップ、t̂・雑音は推定ネットワーク（`{meta['estimator']}`）。"
        f"最終版 = 適応 λ（τ={ri.TAU}）＋適応的な RL-DC（σ̂_b ≥ s0 で α={ALPHAS}、最後のステップは外す。"
        "s0 は改良 TransUNet 1.0、時刻条件付き NAFNet 1.25）。",
        "",
        "重み: " + "、".join(f"{tc.MODELS[k][0]} `{v}`" for k, v in meta["models"].items()),
        "",
    ]
    for i, name in enumerate(("PSNR [dB]", "SSIM", "LPIPS")):
        L += [f"## {name}（平均）", ""]
        L += ["| 方法 | " + " | ".join(NOISES) + " |", "|---|" + "---|" * len(NOISES)]
        for m in methods:
            vals = [np.mean([r["m"][m][i] for r in by[n]]) for n in NOISES]
            f = "{:.2f}" if i == 0 else "{:.4f}"
            L.append(f"| {label(m)} | " + " | ".join(f.format(v) for v in vals) + " |")
        L.append("")
    L += ["## 入力より PSNR が下がった画像の割合 / 最低 PSNR [dB]", ""]
    L += ["| 方法 | " + " | ".join(NOISES) + " |", "|---|" + "---|" * len(NOISES)]
    for m in methods[1:]:
        cells = []
        for n in NOISES:
            worse = np.mean([r["m"][m][0] < r["m"]["ボケ入力"][0] for r in by[n]])
            low = min(r["m"][m][0] for r in by[n])
            cells.append(f"{worse:.0%} / {low:.1f}")
        L.append(f"| {label(m)} | " + " | ".join(cells) + " |")
    L += ["", "## 推定値（平均 ± 標準偏差）", ""]
    L += [
        "| 雑音 | 推定した雑音 | λ | σ̂_b | RL-DC を使った割合（改良 TransUNet / 時刻条件付き NAFNet） |"
    ]
    L += ["|---|---|---|---|---|"]
    for n in NOISES:
        rs = by[n]

        def ms(key: str, rs=rs) -> str:
            v = [r[key] for r in rs]
            return f"{np.mean(v):.4f} ± {np.std(v):.4f}"

        on = " / ".join(f"{np.mean([r['rl_on'][k] for r in rs]):.0%}" for k in S0)
        L.append(f"| {n} | {ms('noise_hat')} | {ms('lambda')} | {ms('sigma_hat')} | {on} |")
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["method", "noise", "psnr", "ssim", "lpips", "frac_below_input", "min_psnr", "n"]
        )
        for m in methods:
            for n in NOISES:
                rs = by[n]
                a = np.mean([r["m"][m] for r in rs], axis=0)
                worse = np.mean([r["m"][m][0] < r["m"]["ボケ入力"][0] for r in rs])
                low = min(r["m"][m][0] for r in rs)
                w.writerow(
                    [
                        label(m),
                        n,
                        f"{a[0]:.2f}",
                        f"{a[1]:.4f}",
                        f"{a[2]:.4f}",
                        f"{worse:.3f}",
                        f"{low:.2f}",
                        len(rs),
                    ]
                )
    print("✅", REPORT, CSV_OUT)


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
