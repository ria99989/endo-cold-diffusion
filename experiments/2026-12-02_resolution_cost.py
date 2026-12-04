"""解像度ごとのパラメータ数・浮動小数点演算の回数・最大メモリ（査読者 3 の M4、2026-12-02、研究メモ §96）。

予測ネットワーク 2 つ（改良 TransUNet・時刻条件付き NAFNet、表 2a と同じ構造。重みは計算量に関係しないので 100×100 の重み）を、
グレー 1 チャンネル・バッチ 1 で、100・256・512 の正方形の入力に 1 回通したときの値。
浮動小数点演算は torch.utils.flop_counter.FlopCounterMode（積和は 2 回と数える）、最大メモリは torch.cuda.max_memory_allocated（推論、勾配なし）。
メモリが足りない大きさは「不可」と書く。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-02_resolution_cost.py
出力: results/resolution_cost_2026-12-02.md、results/resolution_cost/result.json
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)

SIZES = (100, 256, 512)
OUT = ROOT / "results/resolution_cost"
REPORT = ROOT / "results/resolution_cost_2026-12-02.md"


@torch.no_grad()
def main() -> None:
    run = jt.Runner("cuda")
    res = {}
    for k, name in jt.PRED.items():
        m = run.r.models[k][0]
        res[name] = {"params": sum(p.numel() for p in m.parameters())}
        for s in SIZES:
            x = torch.zeros(1, 1, s, s, device="cuda")
            t = torch.full((1,), 40, dtype=torch.long, device="cuda")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            try:
                with FlopCounterMode(display=False) as fc:
                    m(x, t)
                torch.cuda.synchronize()
                res[name][s] = {
                    "gflops": fc.get_total_flops() / 1e9,
                    "mem_mb": (torch.cuda.max_memory_allocated() - base) / 2**20,
                }
            except torch.cuda.OutOfMemoryError:
                res[name][s] = None
                torch.cuda.empty_cache()
            print(name, s, res[name][s], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    L = [
        "# 解像度ごとの計算量（2026-12-02、§96）",
        "",
        f"GPU: {torch.cuda.get_device_name(0)}（16 GB）。グレー 1 チャンネル・バッチ 1・1 回の評価。浮動小数点演算 [GFLOPs] / 最大メモリ [MB]。",
        "",
        "| 予測ネットワーク | パラメータ数 | " + " | ".join(f"{s}×{s}" for s in SIZES) + " |",
        "|---|---|" + "---|" * len(SIZES),
    ]
    for name, r in res.items():
        cells = [
            f"{r[s]['gflops']:.1f} / {r[s]['mem_mb']:.0f}" if r[s] else "不可（メモリ不足）"
            for s in SIZES
        ]
        L.append(f"| {name} | {r['params'] / 1e6:.2f} M | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    REPORT.write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
