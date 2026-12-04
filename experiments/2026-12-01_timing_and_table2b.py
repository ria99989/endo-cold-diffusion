"""処理時間の内訳・MAC 数（査読者 2 の A2、査読者 3 の M3）と、劣化をばらした集合（表 2b）での全ての比較手法（査読者 2 の A1）（2026-12-01、研究メモ §85）。

timing  100×100 のグレー、バッチ 1、GPU の同期を取って測る（GPU が他に使われていないときに実行する）。EDD2020 の先頭 50 枚（最初の 5 枚は除く）。
        提案手法（2 つの予測ネットワーク）を、推定器・ネットワークの評価（5 回）・ぼかし D・RL の反復（元の 2 次元の畳み込みと §78 の軽い版）に分けて測る。
        比較手法（NAFNet・Restormer・幅 72 の NAFNet・条件付き DDPM 5/50・InDI 5/50・RDDM 5/50）の 1 枚の時間も測る。
        MAC 数: torch.utils.flop_counter.FlopCounterMode で 1 回の評価の浮動小数点演算の回数を数え、2 で割る（ぼかし・RL の畳み込みも含む）。
table2b 劣化をばらした集合（derived/edd_random_s0.5-2.0_n0-0.05、EDD2020 386 枚、§60）で、表 2 と同じ手法を評価する。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_timing_and_table2b.py --part timing|table2b [--smoke]
出力: results/timing_table2b/{timing,table2b}{,_smoke}.json、results/timing_table2b_2026-12-01.md（部分ごとに追記）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import list_images, load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "rb", ROOT / "experiments/2026-11-27_review_baselines_eval.py"
)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
jt, tc, ri, nf = rb.jt, rb.tc, rb.jt.ri, rb.jt.nf

OUT = ROOT / "results/timing_table2b"
REPORT = ROOT / "results/timing_table2b_2026-12-01.md"
RANDOM_SET = ROOT / "derived/edd_random_s0.5-2.0_n0-0.05"
SKIP: tuple[str, ...] = ()


def sync_time(fn, n_warm: int, ys: list[torch.Tensor]) -> float:
    ts = []
    for i, y in enumerate(ys):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(y)
        torch.cuda.synchronize()
        if i >= n_warm:
            ts.append(time.perf_counter() - t0)
    return float(np.mean(ts))


def macs(fn, y) -> float:
    with FlopCounterMode(display=False) as fc:
        fn(y)
    return fc.get_total_flops() / 2


@torch.no_grad()
def part_timing(smoke: bool) -> dict:
    dev = "cuda"
    run = rb.Runner(dev)
    r = run.base.r
    paths = hc_paths()[: 8 if smoke else 55]
    ys = [load_image(p, 100).unsqueeze(0).to(dev) for p in paths]
    warm = 2 if smoke else 5
    res: dict = {"components": {}, "methods": {}, "macs": {}, "params": {}}
    t_mid = torch.full((1,), 40, dtype=torch.long, device=dev)
    comp = {
        "推定器 1 回": lambda y: r.est(y),
        "ぼかし D 1 回": lambda y: r.d.blur(y, t_mid),
        "RL 10 回（元）": lambda y: r.d.apply_richardson_lucy(y, y, 10, 0.1, psf_t=40),
        "RL 10 回（軽い版）": lambda y: r.d.apply_richardson_lucy_fast(y, y, 10, 0.1, 40),
    }
    for k in jt.PRED:
        comp[f"{jt.PRED[k]} 1 回"] = lambda y, k=k: r.models[k][0](y, t_mid)
    for name, fn in comp.items():
        res["components"][name] = sync_time(fn, warm, ys)
        res["macs"][name] = macs(fn, ys[0])
    for k in jt.PRED:
        res["params"][jt.PRED[k]] = sum(p.numel() for p in r.models[k][0].parameters())
    res["params"]["推定器"] = sum(p.numel() for p in r.est.parameters())

    def pm(k: str, fast: bool):
        def f(y):
            th, nh = r.est.estimate(y, tc.T)
            orig = r.d.apply_richardson_lucy
            if fast:
                r.d.apply_richardson_lucy = lambda a, b, n, al, psf_t=None: (
                    r.d.apply_richardson_lucy_fast(a, b, n, al, psf_t)
                )
            try:
                return run.base.final(k, y, int(th[0]), float(nh[0]))
            finally:
                r.d.apply_richardson_lucy = orig

        return f

    fns = {f"提案手法（{jt.PRED[k]}）": pm(k, False) for k in jt.PRED}
    fns.update({f"提案手法（{jt.PRED[k]}、軽い RL）": pm(k, True) for k in jt.PRED})
    for k, fn in run.fns().items():
        if k in ("input", "unet_v2", "tcnaf_indep") or k in SKIP or k.startswith("ddpm_init"):
            continue
        fns[rb.METHODS[k]] = fn
    # パレート図（査読者 3 の M3 (c)）のため、条件付き DDPM の 10・20・30 ステップも測る
    for s in (10, 20, 30):
        fns[f"条件付き DDPM {s} ステップ"] = lambda y, s=s: r.dd.sample(r.ddpm, y, s, rb.cd.gen(0))
    for name, fn in fns.items():
        res["methods"][name] = sync_time(fn, warm, ys)
        res["macs"][name] = macs(fn, ys[0])
        print(
            f"  {name}: {res['methods'][name] * 1000:.1f} ms、{res['macs'][name] / 1e9:.2f} GMAC",
            flush=True,
        )
    res["gpu"] = torch.cuda.get_device_name(0)
    return res


def hc_paths() -> list[Path]:
    return jt.hc.test_sets()[0][1]


@torch.no_grad()
def part_table2b(smoke: bool) -> dict:
    dev = "cuda"
    run = rb.Runner(dev)
    sc = tc.Scorer(dev)
    c = slice(jt.BORDER, -jt.BORDER)
    fns = {k: f for k, f in run.fns().items() if k not in SKIP}
    paths = list_images(RANDOM_SET)[: 2 if smoke else None]
    for p in paths:
        y = load_image(p, 100).unsqueeze(0).to(dev)
        gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
        for k, fn in fns.items():
            sc.add(k, gt[c, c], to_uint8(fn(y)[0])[c, c])
    return {
        "n": len(paths),
        "per_image": {k: v for k, v in sc.acc.items()},
        "means": {k: v for k, v in sc.means().items()},
    }


def report(part: str, res: dict) -> str:
    L = [f"## {part}（2026-12-01）", ""]
    if part == "timing":
        L += [
            f"GPU: {res['gpu']}。100×100 のグレー、バッチ 1、EDD2020 の 50 枚の平均。MAC は 1 回の評価の積和の回数。",
            "",
            "| 部分 | 時間 [ms] | MAC [G] |",
            "|---|---|---|",
        ]
        for k, v in res["components"].items():
            L.append(f"| {k} | {v * 1000:.2f} | {res['macs'][k] / 1e9:.3f} |")
        L += ["", "| 方法（1 枚、推定を含む） | 時間 [ms] | MAC [G] |", "|---|---|---|"]
        for k, v in res["methods"].items():
            L.append(f"| {k} | {v * 1000:.1f} | {res['macs'][k] / 1e9:.2f} |")
        L += [
            "",
            "パラメータ数: " + "、".join(f"{k} {v / 1e6:.2f} M" for k, v in res["params"].items()),
        ]
    else:
        L += [
            f"劣化をばらした集合（σ ∼ U(0.5, 2.0)、σn ∼ U(0, 0.05)、{res['n']} 枚）。中央 84×84 の PSNR / SSIM / LPIPS。",
            "",
            "| 方法 | PSNR / SSIM / LPIPS |",
            "|---|---|",
        ]
        best = min(v[2] for k, v in res["means"].items() if k != "input")
        for k, v in res["means"].items():
            lp = f"**{v[2]:.4f}**" if v[2] == best else f"{v[2]:.4f}"
            L.append(f"| {rb.METHODS.get(k, k)} | {v[0]:.2f} / {v[1]:.4f} / {lp} |")
    text = "\n".join(L) + "\n\n"
    old = (
        REPORT.read_text("utf-8")
        if REPORT.exists()
        else "# 処理時間の内訳・MAC 数と、表 2b（2026-12-01）\n\n"
    )
    old = re.sub(rf"## {part}（2026-12-01）\n.*?(?=\n## |\Z)", "", old, flags=re.S)
    REPORT.write_text(old.rstrip() + "\n\n" + text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("timing", "table2b"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = {"timing": part_timing, "table2b": part_table2b}[a.part](a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.part}{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    if not a.smoke:
        print(report(a.part, res))


if __name__ == "__main__":
    main()
