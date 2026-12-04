"""拡散モデルの比較手法のステップ数を、提案手法と同じ規則で検証用の画像から選ぶ（査読者 2 の A4 (iii)）と、
パレート図（査読者 3 の M3 (c)）の LPIPS（2026-12-01、研究メモ §91）。

方法: 条件付き DDPM・InDI・RDDM（表 2a と同じ重み）を、ステップ数 5・10・20・30・50 で動かす。
val   検証用の 160 枚（tc.val_sets()、σ = 0.75〜2.0 と雑音 0・0.05、各 20 枚。α・s0 を選んだ画像と同じ）で、
      「PSNR が最良のステップ数から 0.1 dB 以内のうち LPIPS が最小」を方法ごとに選ぶ（提案手法と同じ規則）。
test  主な集合（EDD2020 386 枚）で全てのステップ数を評価する（パレート図の点。選んだステップ数の行が表 2a に入る）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_baseline_steps.py [--smoke]
出力: results/baseline_steps/result{,_smoke}.json、results/baseline_steps_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "rb", ROOT / "experiments/2026-11-27_review_baselines_eval.py"
)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
jt, tc = rb.jt, rb.tc

OUT = ROOT / "results/baseline_steps"
REPORT = ROOT / "results/baseline_steps_2026-12-01.md"
STEPS = (5, 10, 20, 30, 50)
PSNR_TOL = 0.1


def samplers(run) -> dict:
    r, n = run.base.r, run.new
    g = lambda: rb.cd.gen(0)  # noqa: E731
    out = {}
    for s in STEPS:
        out[f"ddpm|{s}"] = lambda y, s=s: r.dd.sample(r.ddpm, y, s, g())
        out[f"indi|{s}"] = lambda y, s=s: rb.indi_sample(n["indi"][0], y, s)
        out[f"rddm|{s}"] = lambda y, s=s: run.rddm.sample(n["rddm"][0], y, s, g())
    return out


@torch.no_grad()
def evaluate(images: list[tuple[Path, Path]], fns: dict, sc) -> dict:
    c = slice(jt.BORDER, -jt.BORDER)
    sc.acc.clear()
    for p, gt_path in images:
        y = load_image(p, 100).unsqueeze(0).to("cuda")
        gt = load_gray(gt_path, (100, 100))
        for k, fn in fns.items():
            sc.add(k, gt[c, c], to_uint8(fn(y)[0])[c, c])
    return {k: [float(x) for x in v] for k, v in sc.means().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    n = 2 if a.smoke else None
    run = rb.Runner("cuda")
    sc = tc.Scorer("cuda")
    fns = samplers(run)
    val = [
        (f, tc.VAL_GT / f"{f.stem}.jpg")
        for _, ps, _ in tc.val_sets()
        for f in ps[: n or tc.VAL_PER_SET]
    ]
    test = [(p, tc.EDD_GT / f"{p.stem}.jpg") for p in jt.test_sets()[0][1][:n]]
    res = {"val": evaluate(val, fns, sc)}
    print("検証用 完了", flush=True)
    res["test"] = evaluate(test, fns, sc)
    sel = {}
    for m in ("ddpm", "indi", "rddm"):
        v = {s: res["val"][f"{m}|{s}"] for s in STEPS}
        best = max(x[0] for x in v.values())
        sel[m] = min((s for s in STEPS if v[s][0] >= best - PSNR_TOL), key=lambda s: v[s][2])
    res["selected"] = sel
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (OUT / f"result{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    L = [
        "# 拡散モデルの比較手法のステップ数の選択と、パレート図の LPIPS（2026-12-01、§91）",
        "",
        f"選んだステップ数（検証用 {len(val)} 枚、PSNR が最良から {PSNR_TOL} dB 以内で LPIPS 最小）: "
        + "、".join(f"{m} {s}" for m, s in sel.items()),
        "",
        "| 方法 | ステップ | 検証用 PSNR / LPIPS | EDD2020 PSNR / LPIPS |",
        "|---|---|---|---|",
    ]
    for k in fns:
        m, s = k.split("|")
        mark = " ✓" if int(s) == sel[m] else ""
        v, t = res["val"][k], res["test"][k]
        L.append(f"| {m}{mark} | {s} | {v[0]:.2f} / {v[2]:.4f} | {t[0]:.2f} / {t[2]:.4f} |")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
