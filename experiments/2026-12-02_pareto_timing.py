"""パレート図（査読者 3 の M3 (c)）のため、InDI・RDDM の 10・20・30 ステップの 1 枚の時間を、§85 と同じ条件で測る（2026-12-02）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-02_pareto_timing.py
出力: results/timing_table2b/timing_extra.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tt", ROOT / "experiments/2026-12-01_timing_and_table2b.py"
)
tt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tt)
rb = tt.rb


@torch.no_grad()
def main() -> None:
    run = rb.Runner("cuda")
    n = run.new
    ys = [load_image(p, 100).unsqueeze(0).to("cuda") for p in tt.hc_paths()[:55]]
    g = lambda: rb.cd.gen(0)  # noqa: E731
    res = {}
    for s in (10, 20, 30):
        res[f"InDI {s} ステップ"] = tt.sync_time(
            lambda y, s=s: rb.indi_sample(n["indi"][0], y, s), 5, ys
        )
        res[f"RDDM {s} ステップ"] = tt.sync_time(
            lambda y, s=s: run.rddm.sample(n["rddm"][0], y, s, g()), 5, ys
        )
        print(s, res[f"InDI {s} ステップ"], res[f"RDDM {s} ステップ"], flush=True)
    (ROOT / "results/timing_table2b/timing_extra.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), "utf-8"
    )


if __name__ == "__main__":
    main()
