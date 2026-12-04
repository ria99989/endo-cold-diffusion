"""報告する基準を使わない α・s0 の選び方（査読者 2 の A4 (ii)、2026-12-01、研究メモ §86）。

査読者の提案どおり、α と s0 を検証用の σ = 0.75 の集合とノイズ 0.05 の集合（各 20 枚、results/reselect_hparams/result.json に
保存済みの画像ごとの値）だけで、元と同じ規則（RL-DC なしから PSNR の低下 0.1 dB 以内で LPIPS 最小）で選び直す。
両方の予測ネットワークで α = 0.1・s0 = 1.75 が選ばれた（今は TransUNet 0.15・1.5、NAFNet 0.1・1.0）。
選んだ値で、表 2・アブレーションと同じテスト集合（jt.test_sets()）を 1 回だけ評価し、今の値・RL-DC なしと比べる。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_alt_selection.py [--smoke]
出力: results/alt_selection/result{,_smoke}.json、results/alt_selection_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jt = _load("jt", "2026-10-17_journal_tables.py")
rh = _load("rh", "2026-10-18_reselect_hparams.py")
tc, nf = jt.tc, jt.nf

OUT = ROOT / "results/alt_selection"
REPORT = ROOT / "results/alt_selection_2026-12-01.md"
SEL_SETS = ("σ=0.75", "σ=2.0・ノイズ 0.05")


def reselect() -> dict[str, tuple[float, float]]:
    """検証用の σ = 0.75 とノイズ 0.05 の集合だけで α・s0 を選ぶ。"""
    r = json.loads((ROOT / "results/reselect_hparams/result.json").read_text("utf-8"))
    out = {}
    for k in jt.PRED:
        rows = [x for x in r["rldc_rows"][k] if x["set"] in SEL_SETS]
        out[k] = tuple(rh.select_rldc(rows)[0])
    return out


@torch.no_grad()
def evaluate(sel: dict, smoke: bool) -> list[dict]:
    dev = "cuda"
    run = jt.Runner(dev)
    sc = tc.Scorer(dev)
    c = slice(jt.BORDER, -jt.BORDER)
    cur = {k: (nf.ALPHAS[k], nf.S0[k]) for k in jt.PRED}
    rules = {"今の値": cur, "選び直した値": sel}
    rows = []
    for name, paths, _, _ in jt.test_sets()[:8]:
        for p in paths[: 2 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n_hat = run.r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            m = {}
            for k in jt.PRED:
                nf.S0[k] = float("inf")  # RL-DC なし
                outs = {"RL-DC なし": run.final(k, y, t_hat, n)}
                for rname, rv in rules.items():
                    nf.ALPHAS[k], nf.S0[k] = rv[k]
                    outs[rname] = run.final(k, y, t_hat, n)
                nf.ALPHAS[k], nf.S0[k] = cur[k]
                for v, img in outs.items():
                    sc.acc.clear()
                    sc.add("x", gt[c, c], to_uint8(img[0])[c, c])
                    m[f"{k}|{v}"] = [sc.acc["x"][j][0] for j in range(3)]
            rows.append({"set": name, "stem": p.stem, "m": m})
        print(f"  {name} 完了", flush=True)
    return rows


def report(sel: dict, rows: list[dict], smoke: bool) -> str:
    cur = {k: (nf.ALPHAS[k], nf.S0[k]) for k in jt.PRED}
    L = [
        "# 報告する基準を使わない α・s0 の選び方（2026-12-01、§86）",
        "",
        "検証用の σ = 0.75 とノイズ 0.05 の集合（各 20 枚）だけで選び直した値: "
        + "、".join(f"{jt.PRED[k]} α = {a}・s0 = {s}" for k, (a, s) in sel.items())
        + "。今の値: "
        + "、".join(f"{jt.PRED[k]} α = {a}・s0 = {s}" for k, (a, s) in cur.items())
        + "。",
        "",
        "PSNR [dB] / LPIPS（中央 84×84）。テスト集合は 1 回だけ評価した。",
        "",
    ]
    for k in jt.PRED:
        L += [
            f"## {jt.PRED[k]}",
            "",
            "| 集合 | RL-DC なし | 今の値 | 選び直した値 |",
            "|---|---|---|---|",
        ]
        for s in dict.fromkeys(r["set"] for r in rows):
            rs = [r for r in rows if r["set"] == s]
            cells = []
            for v in ("RL-DC なし", "今の値", "選び直した値"):
                a = np.mean([r["m"][f"{k}|{v}"] for r in rs], axis=0)
                cells.append(f"{a[0]:.2f} / {a[2]:.4f}")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    text = "\n".join(L)
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sel = reselect()
    print("選び直した値:", sel, flush=True)
    rows = evaluate(sel, a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps({"selected": sel, "rows": rows}, ensure_ascii=False), "utf-8"
    )
    print(report(sel, rows, a.smoke))


if __name__ == "__main__":
    main()
