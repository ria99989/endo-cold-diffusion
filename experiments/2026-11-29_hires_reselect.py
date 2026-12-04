"""高解像度・カラーで、適応 λ の τ と RL-DC の有無を val で選び直す（2026-11-29）。

背景: experiments/2026-11-29_hires_eval.py では、100×100 の val で選んだ値（τ = 0.004、RL-DC の α・s0）をそのまま使うと、
提案手法の LPIPS が元の Cold Diffusion（λ = 1、RL-DC なし）より悪かった（EDD2020 338 枚で 0.440〜0.444 対 0.411〜0.423）。
画素が細かくなると同じ雑音の強さでも細部との関係が変わり、λ で観測の雑音を減らすと細部も一緒になめらかにしている可能性がある。
100×100 と同じ手順で、高解像度の val（derived/hr480/val_main・val_sigma1.0、各 40 枚）で選び直し、テストで 1 回だけ確かめる。

設定: τ ∈ {0.004（100×100 の値）, 0.008, 0.012, 0.02, 0.03, 1.0（= λ = 1）} × RL-DC {なし, ボケの強さに応じて（100×100 の α・s0）}。
選び方（100×100 の experiments/2026-10-18_reselect_hparams.py と同じ考え方）: val の 2 集合の平均の LPIPS が最小の設定。PSNR も併記する。
推論は 480×480 をそのまま入れる（hires_eval で切り出しとの差は小さかった）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-29_hires_reselect.py [--smoke] [--report]
出力: results/hires_reselect/{val,test}{,_smoke}.json、results/hires_reselect_2026-11-29{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"

_spec = importlib.util.spec_from_file_location(
    "hires_eval", ROOT / "experiments/2026-11-29_hires_eval.py"
)
he = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(he)
ri, nf, tc = he.ri, he.nf, he.tc

OUT = ROOT / "results/hires_reselect"
REPORT = ROOT / "results/hires_reselect_2026-11-29.md"
TAUS = (0.004, 0.008, 0.012, 0.02, 0.03, 1.0)
PREDS = ("unet_v2", "tcnaf_indep")


def settings() -> list[tuple[float, bool]]:
    return [(t, rl) for t in TAUS for rl in (False, True)]


def name(tau: float, rl: bool) -> str:
    return f"tau{tau}|{'rl' if rl else 'norl'}"


@torch.no_grad()
def evaluate(
    sets: tuple[str, ...], cfgs: dict[str, list[tuple[float, bool]]], smoke: bool
) -> list[dict]:
    dev = "cuda"
    run = he.Runner(dev)
    sc = he.Scorer(dev)
    rows = []
    for s in sets:
        paths = sorted((he.DATA / s / "blurry").glob("*.png"))[: 2 if smoke else None]
        for p in paths:
            y = he.load_rgb(p, dev)
            gt = np.asarray(Image.open(he.DATA / s / "gt" / p.name).convert("RGB"))
            t_hat, n = run.estimate(y, "full")
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            m = {}
            for k in PREDS:
                for tau, rl in cfgs[k]:
                    lam = carry_from_noise(torch.tensor([n], device=dev), ri.STEPS, tau)
                    on = rl and float(run.d.sigmas[t_hat]) >= nf.S0[k] * he.SCALE
                    variant = f"最後は外す（α={nf.ALPHAS[k]}）" if on else "RL-DC なし"
                    x = ri.restore(run.m[k][0], run.d, y, t_hat, s_tot, lam, variant)[0]
                    m[f"{k}|{name(tau, rl)}"] = sc(gt, he.to_u8(x))
            rows.append({"set": s, "stem": p.stem, "m": m})
        print(f"  {s} 完了（{len(paths)} 枚）", flush=True)
    return rows


def means(rows: list[dict], key: str, sets: tuple[str, ...]) -> np.ndarray:
    """集合ごとの平均を、さらに集合の間で平均する（PSNR, SSIM, LPIPS）。"""
    return np.mean(
        [np.mean([r["m"][key] for r in rows if r["set"] == s], axis=0) for s in sets], axis=0
    )


def select(val: list[dict]) -> dict[str, tuple[float, bool]]:
    out = {}
    for k in PREDS:
        best = min(settings(), key=lambda c: means(val, f"{k}|{name(*c)}", he.VAL_SETS)[2])
        out[k] = best
    return out


def report(val: list[dict], test: list[dict] | None, sel: dict, smoke: bool) -> str:
    L = [
        "# 高解像度・カラーで τ と RL-DC の有無を val で選び直す（2026-11-29）",
        "",
        "値は PSNR [dB] / SSIM / LPIPS（中央 400×400、RGB）。val は 2 集合（σ = 2.0・1.0 相当、各 40 枚）の平均。τ = 1.0 は λ = 1（元の Cold Diffusion と同じ更新）。",
        "",
        "## val",
        "",
    ]
    for k in PREDS:
        L += [
            f"### {tc.MODELS[k][0] if hasattr(tc, 'MODELS') and k in tc.MODELS else k}",
            "",
            "| τ | RL-DC | val の平均 |",
            "|---|---|---|",
        ]
        for tau, rl in settings():
            v = means(val, f"{k}|{name(tau, rl)}", he.VAL_SETS)
            mark = " ◎" if sel[k] == (tau, rl) else ""
            L.append(
                f"| {tau}{mark} | {'あり' if rl else 'なし'} | {v[0]:.2f} / {v[1]:.4f} / {v[2]:.4f} |"
            )
        L.append("")
    L += [
        f"選んだ設定: {json.dumps({k: {'tau': v[0], 'rl': v[1]} for k, v in sel.items()}, ensure_ascii=False)}",
        "",
    ]
    if test:
        L += ["## テスト（選んだ設定と、100×100 の設定・元の Cold Diffusion）", ""]
        for s in dict.fromkeys(r["set"] for r in test):
            rs = [r for r in test if r["set"] == s]
            L += [
                f"### {s}（{len(rs)} 枚）",
                "",
                "| 予測 | 設定 | PSNR / SSIM / LPIPS |",
                "|---|---|---|",
            ]
            for k in PREDS:
                for tau, rl in dict.fromkeys([sel[k], (0.004, True), (1.0, False)]):
                    lab = (
                        "選んだ設定"
                        if (tau, rl) == sel[k]
                        else ("100×100 の設定" if tau == 0.004 else "元の Cold Diffusion")
                    )
                    v = np.mean([r["m"][f"{k}|{name(tau, rl)}"] for r in rs], axis=0)
                    L.append(
                        f"| {k} | {lab}（τ={tau}、RL-DC {'あり' if rl else 'なし'}） | {v[0]:.2f} / {v[1]:.4f} / {v[2]:.4f} |"
                    )
            L.append("")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    pv, pt = OUT / f"val{sfx}.json", OUT / f"test{sfx}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report:
        val = evaluate(he.VAL_SETS, {k: settings() for k in PREDS}, a.smoke)
        pv.write_text(json.dumps(val, ensure_ascii=False), "utf-8")
        sel = select(val)
        cfgs = {k: list(dict.fromkeys([sel[k], (0.004, True), (1.0, False)])) for k in PREDS}
        test = evaluate(he.TEST_SETS, cfgs, a.smoke)
        pt.write_text(json.dumps(test, ensure_ascii=False), "utf-8")
    val = json.loads(pv.read_text("utf-8"))
    test = json.loads(pt.read_text("utf-8")) if pt.exists() else None
    print(report(val, test, select(val), a.smoke))


if __name__ == "__main__":
    main()
