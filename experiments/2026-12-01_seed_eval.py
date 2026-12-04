"""学習のシードを変えた予測ネットワークでの、表 2a の主な指標の平均 ± 標準偏差（査読者 2 の A4 (iv)、査読者 3 の細かい懸念 4、
2026-12-01、研究メモ §87）。

シード 0 は元の run（cold_*_trainsplit）、シード 1・2 は runs/seeds_queue.sh で学習し直したもの（設定は同じで seed だけ違う）。
推定ネットワークと推論のハイパーパラメータ（τ・α・s0）は元のまま。主な集合（386 枚）と雑音 0.05（97 枚）で、
提案手法（最終版）と Cold Diffusion（λ = 1、RL-DC なし）を評価する。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_seed_eval.py [--smoke]
出力: results/seed_eval/result{,_smoke}.json、results/seed_eval_2026-12-01{,_smoke}.md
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc, ri = jt.tc, jt.ri

OUT = ROOT / "results/seed_eval"
REPORT = ROOT / "results/seed_eval_2026-12-01.md"
RUN_NAME = {"unet_v2": "cold_unet_v2_trainsplit", "tcnaf_indep": "cold_nafnet_indep_trainsplit"}


def seed_run(key: str, seed: int) -> Path:
    name = RUN_NAME[key] + ("" if seed == 0 else f"_seed{seed}")
    runs = sorted(
        p for p in (ROOT / "runs").glob(f"*_{name}") if (p / "checkpoints/last.pt").exists()
    )
    return runs[-1]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = jt.Runner("cuda")
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    sets = jt.test_sets()[:2]
    res: dict = {"runs": {}, "means": {}}
    for seed in (0, 1, 2):
        for k in jt.PRED:
            rp = seed_run(k, seed)
            res["runs"][f"{k}|{seed}"] = rp.name
            model = run.r.models[k][0]
            model.load_state_dict(
                torch.load(rp / "checkpoints/last.pt", map_location="cuda", weights_only=True)
            )
            for name, paths, _, _ in sets:
                sc.acc.clear()
                for p in paths[: 3 if a.smoke else None]:
                    y = load_image(p, 100).unsqueeze(0).to("cuda")
                    gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
                    t_hat, n_hat = run.r.est.estimate(y, tc.T)
                    t_hat, n = int(t_hat[0]), float(n_hat[0])
                    s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
                    cold = ri.restore(model, run.r.d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
                    sc.add("cold", gt[c, c], to_uint8(cold[0])[c, c])
                    sc.add("pm", gt[c, c], to_uint8(run.final(k, y, t_hat, n)[0])[c, c])
                for v, m in sc.means().items():
                    res["means"][f"{name}|{k}|{v}|{seed}"] = m
            print(f"  シード {seed}・{k} 完了（{rp.name}）", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (OUT / f"result{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    L = [
        "# 学習のシードを変えた予測ネットワークでの主な指標（2026-12-01、§87）",
        "",
        "3 つのシード（0・1・2）の平均 ± 標準偏差。PSNR [dB] / LPIPS。",
        "",
        "| 集合 | 予測ネットワーク | Cold Diffusion（λ = 1） | 提案手法 |",
        "|---|---|---|---|",
    ]
    for name, _, _, _ in sets:
        for k in jt.PRED:
            cells = []
            for v in ("cold", "pm"):
                x = np.array([res["means"][f"{name}|{k}|{v}|{s}"][:3] for s in (0, 1, 2)])
                mu, sd = x.mean(0), x.std(0, ddof=1)
                cells.append(f"{mu[0]:.2f} ± {sd[0]:.2f} / {mu[2]:.4f} ± {sd[2]:.4f}")
            L.append(f"| {name} | {jt.PRED[k]} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
