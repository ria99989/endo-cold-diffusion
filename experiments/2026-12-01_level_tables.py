"""図 4（雑音の水準）・図 5（ボケの強さ）の水準ごとの値の表と、Holm の補正をした検定（査読者 2 の B5、2026-12-01、研究メモ §89）。

noise  図 4: 保存済みの画像ごとの値（results/noise_final/rows.json、results/noise_ddpm/rows.json、97 枚 × 8 水準）から CPU で計算。
blur   図 5: ボケの強さの集合（σ = 0.75〜2.0、各 40 枚）は平均しか残っていないので、
       experiments/2026-10-17_journal_tables.py の Runner.run で画像ごとの値を出し直す（同じ重み・同じ乱数。平均が表と一致するか確かめる）。
検定: 各水準で、提案手法（2 つの予測ネットワーク）と各比較手法（NAFNet・Restormer・条件付き DDPM 5・50）の PSNR・LPIPS の
      対応のある Wilcoxon の符号順位検定（両側）。水準ごとの全ての比較（2 × 4 × 2 = 16 個）を Holm 法で補正する（表 2 と同じ考え方）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_level_tables.py --part noise|blur [--smoke]
出力: results/level_tables/{noise,blur}{,_smoke}.json、results/level_tables_2026-12-01.md（部分ごとに追記）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


js = _load("js", "2026-11-05_journal_stats.py")

OUT = ROOT / "results/level_tables"
REPORT = ROOT / "results/level_tables_2026-12-01.md"
NAMES = {
    "nafnet": "NAFNet",
    "restormer": "Restormer",
    "ddpm5": "DDPM 5",
    "ddpm50": "DDPM 50",
    "unet_v2": "提案（TransUNet）",
    "tcnaf_indep": "提案（NAFNet）",
}
PM = ("unet_v2", "tcnaf_indep")
BASE = ("nafnet", "restormer", "ddpm5", "ddpm50")
NOISE_KEYS = {
    "NAFNet（直接回帰）": "nafnet",
    "Restormer（直接回帰）": "restormer",
    "DDPM S=5": "ddpm5",
    "DDPM S=50": "ddpm50",
    "unet_v2|最終版": "unet_v2",
    "tcnaf_indep|最終版": "tcnaf_indep",
}


def noise_levels() -> dict[str, dict[str, np.ndarray]]:
    """{水準: {方法: (画像, [PSNR, SSIM, LPIPS])}}。"""
    rows = {}
    for f in ("noise_final", "noise_ddpm"):
        for r in json.loads((ROOT / f"results/{f}/rows.json").read_text("utf-8"))[1:]:
            d = rows.setdefault(r["noise"], {}).setdefault(r["stem"], {})
            d.update({NOISE_KEYS[k]: v for k, v in r["m"].items() if k in NOISE_KEYS})
    out = {}
    for lv, imgs in rows.items():
        stems = sorted(imgs)
        out[f"σn = {lv}"] = {k: np.array([imgs[s][k] for s in stems]) for k in NAMES}
    return out


def blur_levels(smoke: bool) -> dict[str, dict[str, np.ndarray]]:
    import torch

    from deblur.data import load_image
    from deblur.evaluate import load_gray

    jt, tc = js.jt, js.tc
    run = jt.Runner("cuda")
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    out = {}
    with torch.no_grad():
        for name, paths, sig, noise in jt.test_sets():
            if not name.startswith("ボケ σ="):
                continue
            m: dict = {k: [] for k in NAMES}
            for p in paths[: 3 if smoke else None]:
                y = load_image(p, 100).unsqueeze(0).to("cuda")
                gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
                res = run.run(y, sig, noise)
                for k in NAMES:
                    sc.acc.clear()
                    sc.add("x", gt[c, c], res[k][c, c])  # run() は uint8 の画像を返す
                    m[k].append([sc.acc["x"][j][0] for j in range(3)])
            out[name] = {k: np.array(v) for k, v in m.items()}
            print(f"  {name} 完了", flush=True)
    return out


def tests(levels: dict) -> dict:
    res = {}
    for lv, m in levels.items():
        rows = []
        for pm in PM:
            for b in BASE:
                for j, met in ((0, "PSNR"), (2, "LPIPS")):
                    d = m[pm][:, j] - m[b][:, j]
                    p = float(wilcoxon(d).pvalue) if len(d) > 5 and np.any(d) else float("nan")
                    rows.append([pm, b, met, float(d.mean()), p])
        adj = js.holm([r[-1] for r in rows])
        res[lv] = {
            "mean": {k: v.mean(axis=0).tolist() for k, v in m.items()},
            "n": len(next(iter(m.values()))),
            "tests": [r + [a] for r, a in zip(rows, adj, strict=True)],
        }
    return res


def report(part: str, res: dict) -> str:
    title = {"noise": "図 4（雑音の水準、97 枚）", "blur": "図 5（ボケの強さ、各 40 枚）"}[part]
    L = [f"## {part}: {title}（2026-12-01）", "", "PSNR [dB] / LPIPS の平均（中央 84×84）。", ""]
    L += ["| 水準 | " + " | ".join(NAMES.values()) + " |", "|---|" + "---|" * len(NAMES)]
    for lv, r in res.items():
        best = min(r["mean"][k][2] for k in NAMES)
        cells = []
        for k in NAMES:
            v = r["mean"][k]
            lp = f"**{v[2]:.4f}**" if v[2] == best else f"{v[2]:.4f}"
            cells.append(f"{v[0]:.2f} / {lp}")
        L.append(f"| {lv} | " + " | ".join(cells) + " |")
    L += [
        "",
        "提案手法 − 比較手法の LPIPS の差と Holm 補正後の p（水準ごとに 16 個の比較で補正。負なら提案手法が良い）。",
        "",
        "| 水準 | " + " | ".join(f"{NAMES[pm]} − {NAMES[b]}" for pm in PM for b in BASE) + " |",
        "|---|" + "---|" * (len(PM) * len(BASE)),
    ]
    for lv, r in res.items():
        cells = [f"{t[3]:+.4f}（{t[5]:.1e}）" for t in r["tests"] if t[2] == "LPIPS"]
        L.append(f"| {lv} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n\n"
    old = (
        REPORT.read_text("utf-8")
        if REPORT.exists()
        else "# 図 4・図 5 の水準ごとの値と検定（2026-12-01、§89）\n\n"
    )
    old = re.sub(rf"## {part}: .*?(?=\n## |\Z)", "", old, flags=re.S)
    REPORT.write_text(old.rstrip() + "\n\n" + text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("noise", "blur"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    levels = noise_levels() if a.part == "noise" else blur_levels(a.smoke)
    res = tests(levels)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.part}{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    if not a.smoke:
        print(report(a.part, res))


if __name__ == "__main__":
    main()
