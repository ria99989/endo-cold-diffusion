"""零空間の解析の補足（査読者 2 の A5、2026-12-01、研究メモ §88）。

1. 零空間を決める周波数 f_c を 0.5 倍・1 倍・2 倍にして、足した成分・足りない成分を計算し直す（結論が f_c に依存しないか）。
2. 提案手法と 50 ステップの条件付き DDPM の、足した成分の差の対応のある検定（Wilcoxon の符号順位検定、画像ごと）。

復元画像は experiments/2026-10-17_hallucination_map.py --generate で保存したもの
（runs/20261018_hallucination_outputs_trainsplit、表 5 と同じ）を使う。GPU は使わない。
指標の定義は hallucination_map.py の analyze() と同じ（f_c の倍率だけを変える）。1 倍が表 5 と一致することを確かめる。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_nullspace_fc_test.py [--smoke]
出力: results/nullspace_fc/result{,_smoke}.json、results/nullspace_fc_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.evaluate import load_gray  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "hm", ROOT / "experiments/2026-10-17_hallucination_map.py"
)
hm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hm)
hc, tc = hm.hc, hm.tc

OUT = ROOT / "results/nullspace_fc"
REPORT = ROOT / "results/nullspace_fc_2026-12-01.md"
FACTORS = (0.5, 1.0, 2.0)
METHODS = ("nafnet", "restormer", "ddpm5", "ddpm50", "unet_v2", "tcnaf_indep")
PM = ("unet_v2", "tcnaf_indep")


def analyze(smoke: bool) -> dict:
    root = hm.out_root(False)
    res: dict = {}
    for sname, paths in hc.test_sets():
        paths = paths[: 3 if smoke else None]
        gts = {p.stem: hm.to_f(load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))) for p in paths}
        fc0 = hm.cutoff(list(gts.values()), hm.NOISE[sname])
        imgs = {
            k: {
                p.stem: hm.to_f(Image.open(root / hm.set_dir(sname) / k / f"{p.stem}.png"))
                for p in paths
            }
            for k in METHODS
        }
        res[sname] = {"cutoff": fc0, "n": len(paths), "factors": {}}
        for f in FACTORS:
            fc = min(fc0 * f, 0.5)
            null = hm.FREQ > fc
            rec = {k: {"added": [], "missing": []} for k in METHODS}
            for p in paths:
                gi = hm.inner(hm.project(gts[p.stem], null)).ravel()
                for k in METHODS:
                    xi = hm.inner(hm.project(imgs[k][p.stem], null)).ravel()
                    a = float(gi @ xi / (gi @ gi))
                    rec[k]["added"].append(float(np.sum((xi - a * gi) ** 2) / (gi @ gi)))
                    rec[k]["missing"].append((1 - a) ** 2)
            tests = {}
            for k in PM:
                d = np.array(rec[k]["added"]) - np.array(rec["ddpm50"]["added"])
                p_val = float(wilcoxon(d).pvalue) if len(d) > 5 else float("nan")
                tests[k] = {
                    "diff_mean": float(d.mean()),
                    "p": p_val,
                    "frac_less": float((d < 0).mean()),
                }
            res[sname]["factors"][str(f)] = {"fc": fc, "per_image": rec, "test_vs_ddpm50": tests}
        print(f"  {sname} 完了（f_c = {fc0:.3f}）", flush=True)
    return res


def report(res: dict, smoke: bool) -> str:
    L = [
        "# 零空間の解析: f_c を変えた再計算と、50 ステップの DDPM との検定（2026-12-01、§88）",
        "",
        "足した成分 / 足りない成分（0〜1、正解の零空間のエネルギーに対する比、画像の平均）。",
        "検定は提案手法 − 50 ステップの DDPM の足した成分の差（Wilcoxon の符号順位検定、画像ごとの対応あり）。",
        "",
    ]
    for sname, s in res.items():
        L += [f"## {sname}（{s['n']} 枚、元の f_c = {s['cutoff']:.3f} 周期/画素）", ""]
        L += [
            "| 方法 | "
            + " | ".join(f"f_c ×{f}（{s['factors'][str(f)]['fc']:.3f}）" for f in FACTORS)
            + " |"
        ]
        L += ["|---|" + "---|" * len(FACTORS)]
        for k in METHODS:
            cells = []
            for f in FACTORS:
                r = s["factors"][str(f)]["per_image"][k]
                cells.append(f"{np.mean(r['added']):.3f} / {np.mean(r['missing']):.3f}")
            L.append(f"| {hc.METHODS.get(k, k)} | " + " | ".join(cells) + " |")
        for k in PM:
            cells = []
            for f in FACTORS:
                t = s["factors"][str(f)]["test_vs_ddpm50"][k]
                cells.append(
                    f"{t['diff_mean']:+.3f}（p = {t['p']:.1e}、{t['frac_less'] * 100:.0f} % の画像で少ない）"
                )
            L.append(f"| 差: {hc.METHODS.get(k, k)} − DDPM 50 | " + " | ".join(cells) + " |")
        L.append("")
    text = "\n".join(L)
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = analyze(a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    print(report(res, a.smoke))


if __name__ == "__main__":
    main()
