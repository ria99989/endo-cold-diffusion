"""ジャーナルの統計の検定と、劣化の推定ネットワークの推定誤差（2026-11-05、研究メモ §45）。

背景: 表 2・3 は平均だけを result.json に残していて、画像ごとの値が無い。査読で「0.101 と 0.103 の差に意味があるか」
「推定ネットワークの誤差はどれくらいか」を聞かれる想定で、次を計算する。

1. 画像ごとの PSNR・SSIM・LPIPS（端の 8 画素を除いた中央。表 2・3 と同じ評価）を、主な集合（386 枚）と雑音 0.05 の集合（97 枚）で、
   experiments/2026-10-17_journal_tables.py の Runner.run で出し直す（同じ重み・同じ乱数。平均が result.json と一致することを確かめる）。
   → 提案手法と各手法の対応のある Wilcoxon の符号順位検定（両側）と、提案手法が良かった画像の割合。
     比較: 提案 vs 直接回帰（NAFNet・Restormer）・条件付き DDPM（5・50 ステップ）、RL-DC の有無（提案 vs ＋適応 λ）、
     2 つの予測ネットワークの間。多重比較は Holm 法で補正する。
2. 推定ネットワークの誤差: 主な集合・雑音 0.05 の集合・ボケ σ=0.75〜2.0 の各 40 枚（どれも真のボケと雑音が分かる）で、
   推定したボケの強さ σ̂_b = σ_{t̂} と雑音 σ̂_n の、真値との差（平均・平均絶対誤差・標準偏差）。

実行（学習し直した重みで）:
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-05_journal_stats.py          （約 30 分）
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-05_journal_stats.py --smoke  （各集合 3 枚）
  python experiments/2026-11-05_journal_stats.py --report
出力: results/journal_stats/per_image.json、results/journal_stats_2026-11-05.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "journal_tables", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc, hc = jt.tc, jt.hc

OUT = ROOT / "results/journal_stats/per_image.json"
REPORT = ROOT / "results/journal_stats_2026-11-05.md"
NOISE_SET = "雑音 0.05（97 枚）"
STAT_SETS = (hc.MAIN, NOISE_SET)
METRICS = ("PSNR", "SSIM", "LPIPS")
# (提案, 相手, 説明)
PAIRS = [
    (p, o, f"{jt.PRED_EN[p]} proposed vs {lab}")
    for p in jt.PRED
    for o, lab in (
        ("nafnet", "NAFNet (direct)"),
        ("restormer", "Restormer (direct)"),
        ("ddpm5", "Cond. DDPM (5 steps)"),
        ("ddpm50", "Cond. DDPM (50 steps)"),
        (f"{p}_cold_lam", "without RL-DC"),
    )
] + [("tcnaf_indep", "unet_v2", "NAFNet proposed vs TransUNet proposed")]


def compute(smoke: bool) -> dict:
    dev = "cuda"
    run = jt.Runner(dev)
    sc = tc.Scorer(dev, border=jt.BORDER)
    res: dict = {"meta": run.r.meta, "border": jt.BORDER, "stems": {}, "est": {}}
    for sname, paths, sigma, noise in jt.test_sets():
        if sname not in STAT_SETS and not sname.startswith("ボケ σ="):
            continue
        paths = paths[: 3 if smoke else None]
        est = []
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            with torch.no_grad():
                t_hat, n_hat = run.r.est.estimate(y, tc.T)
            est.append([float(run.r.d.sigmas[int(t_hat[0])]), float(n_hat[0])])
            if sname in STAT_SETS:
                gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
                for k, img in run.run(y, sigma, noise).items():
                    sc.add((sname, k), gt, img)
        res["est"][sname] = {"sigma": sigma, "noise": noise, "values": est}
        res["stems"][sname] = [p.stem for p in paths]
        print(f"  {sname} 完了（{len(paths)} 枚）", flush=True)
    res["per_image"] = {f"{s}|{k}": v for (s, k), v in sc.acc.items()}
    return res


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, run_max = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run_max
    return adj


def report(smoke: bool) -> None:
    r = json.loads(OUT.with_name(f"per_image{'_smoke' if smoke else ''}.json").read_text("utf-8"))
    pi = r["per_image"]
    ref = json.loads(jt.OUT.read_text(encoding="utf-8"))["metrics"]
    L = [
        "# 統計の検定と推定ネットワークの誤差（2026-11-05）",
        "",
        "スクリプト: `experiments/2026-11-05_journal_stats.py`。評価は表 2・3 と同じ（端の 8 画素を除いた中央）。",
        "",
        "## 0. 平均の再現（result.json との差の最大値）",
        "",
    ]
    diff = 0.0
    for key, v in pi.items():
        if key in ref:
            diff = max(diff, *(abs(np.mean(v[i]) - ref[key][i]) for i in range(3)))
    L += [f"PSNR・SSIM・LPIPS の平均の差の最大値: {diff:.2e}", ""]

    rows = []
    for s in STAT_SETS:
        for a, b, lab in PAIRS:
            for i, m in enumerate(METRICS):
                x, y = np.array(pi[f"{s}|{a}"][i]), np.array(pi[f"{s}|{b}"][i])
                d = x - y
                better = np.mean(d < 0) if m == "LPIPS" else np.mean(d > 0)
                p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
                rows.append([s, lab, m, float(np.mean(d)), float(better), float(p)])
    adj = holm([row[-1] for row in rows])
    L += [
        "## 1. 対応のある Wilcoxon の符号順位検定（両側、Holm 補正）",
        "",
        f"差 = 提案 − 相手の平均。「良い割合」は提案のほうが良かった画像の割合（LPIPS は小さいほう）。補正は全 {len(rows)} 検定で。",
        "",
        "| 集合 | 比較 | 指標 | 差 | 良い割合 | p | p（Holm） |",
        "|---|---|---|---|---|---|---|",
    ]
    for row, pa in zip(rows, adj, strict=True):
        s, lab, m, d, b, p = row
        L.append(f"| {s} | {lab} | {m} | {d:+.4f} | {b:.2f} | {p:.1e} | {pa:.1e} |")
    res = {"tests": [row + [pa] for row, pa in zip(rows, adj, strict=True)]}

    L += [
        "",
        "## 2. 劣化の推定ネットワークの誤差（推定 − 真値）",
        "",
        "| 集合 | 枚数 | 真の σ | σ̂_b の平均 | σ の MAE | σ の標準偏差 | 真の σ_n | σ̂_n の平均 | σ_n の MAE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    est_all = {"sigma": [], "noise": []}
    for s, e in r["est"].items():
        v = np.array(e["values"])
        ds, dn = v[:, 0] - e["sigma"], v[:, 1] - e["noise"]
        est_all["sigma"] += ds.tolist()
        est_all["noise"] += dn.tolist()
        L.append(
            f"| {s} | {len(v)} | {e['sigma']} | {v[:, 0].mean():.3f} | {np.abs(ds).mean():.3f} | "
            f"{ds.std():.3f} | {e['noise']} | {v[:, 1].mean():.4f} | {np.abs(dn).mean():.4f} |"
        )
    ds, dn = np.array(est_all["sigma"]), np.array(est_all["noise"])
    L += [
        "",
        f"全体（{len(ds)} 枚）: σ の MAE {np.abs(ds).mean():.3f}（中央値 {np.median(np.abs(ds)):.3f}、"
        f"95 パーセンタイル {np.percentile(np.abs(ds), 95):.3f}）、σ_n の MAE {np.abs(dn).mean():.4f}"
        f"（95 パーセンタイル {np.percentile(np.abs(dn), 95):.4f}）。σ のスケジュールの間隔は "
        f"{(2.0 - 0.02) / 49:.4f}。",
    ]
    out = REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    OUT.with_name(f"stats{'_smoke' if smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("✅", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        if not tc.TRAIN_SPLIT and not a.smoke:
            raise SystemExit("DEBLUR_TRAIN_SPLIT=1 を付けて実行する（論文の重み）")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        res = compute(a.smoke)
        OUT.with_name(f"per_image{'_smoke' if a.smoke else ''}.json").write_text(
            json.dumps(res, ensure_ascii=False), encoding="utf-8"
        )
    report(a.smoke)


if __name__ == "__main__":
    main()
