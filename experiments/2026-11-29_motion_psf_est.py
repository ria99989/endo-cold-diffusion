"""動きボケの PSF を推定して RL-DC に使うと、真の PSF に近い効果が出るか（2026-11-29、ユーザーの依頼）。

§69 の B では、ガウシアンで学習した予測ネットワークでも、RL-DC に動きボケの真の PSF を与えると +1.1〜2.3 dB・正解との相関も上がった。
実用には PSF の推定が要る。§26 の動きボケ版の推定ネットワーク（estimator_motion: 時刻 t̂ → 長さ 15·t̂/49 画素、向き θ̂）で PSF を作り、
§69 と同じ EDD2020 の動きボケ 5・9・13 画素（各 40 枚、derived/blur_mismatch）で比べる。
方法（予測ネットワークは改良 TransUNet・時刻条件付き NAFNet、λ と雑音は今の推定ネットワーク、RL-DC は最後以外の全てのステップ、N=10）:
  none（RL-DC なし）、gauss（推定した等方ガウシアン、今の RL-DC）、motion_est（推定した直線の PSF）、motion_true（真の PSF）。α = 0.1・0.5。
推定の精度（長さの誤差・向きの誤差）も記録する。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-29_motion_psf_est.py [--smoke]
出力: results/motion_psf_est/per_image{,_smoke}.json、results/motion_psf_est_2026-11-29{,_smoke}.md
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

from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.diffusion import motion_kernels  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "wu", ROOT / "experiments/2026-11-28_rldc_when_useful.py"
)
wu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wu)
jt, tc, ri, bm = wu.jt, wu.tc, wu.ri, wu.bm

EST_RUN = Path("runs/20261011-165033_estimator_motion")  # §26（読み取りのみ）
OUT = ROOT / "results/motion_psf_est"
REPORT = ROOT / "results/motion_psf_est_2026-11-29.md"
CONDS = {"motion5": 5.0, "motion9": 9.0, "motion13": 13.0}
KSIZE = 31
KEYS = wu.KEYS


def load_motion_estimator(dev: str):
    cfg = load_config(EST_RUN / "config.yaml")
    m = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    m.load_state_dict(
        torch.load(EST_RUN / "checkpoints/last.pt", map_location=dev, weights_only=True)
    )
    return m, cfg.diffusion.motion_max_len, cfg.diffusion.num_timesteps


@torch.no_grad()
def evaluate(smoke: bool) -> list[dict]:
    dev = "cuda"
    r = jt.Runner(dev).r
    sc = tc.Scorer(dev)
    mest, max_len, T = load_motion_estimator(dev)
    rows = []
    for cond, true_len in CONDS.items():
        paths = sorted((ROOT / "derived/blur_mismatch" / cond).glob("*.png"))[
            : 2 if smoke else None
        ]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100)).astype(np.float64)
            kern, deg = bm.make_kernel(cond, p.stem)
            k_true = torch.from_numpy(kern).float()[None, None].to(dev)
            tm, _nm, th = mest.estimate_motion(y, T)
            est_len = float(max_len * int(tm[0]) / (T - 1))
            est_deg = float(math.degrees(float(th[0])))
            k_est = motion_kernels(torch.tensor([est_len], device=dev), th.float(), KSIZE)
            ang_err = abs((est_deg - deg + 90) % 180 - 90)
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat = int(t_hat[0])
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            m = {}
            for k in jt.PRED:
                model = r.models[k][0]
                m[f"{k}|none"] = wu.metrics(
                    sc, to_uint8(wu.restore(model, r.d, y, t_hat, lam, 0.0, None)[0]), gt
                )
                for a in (0.1, 0.5):
                    for name, kk in (
                        ("gauss", None),
                        ("motion_est", k_est),
                        ("motion_true", k_true),
                    ):
                        x = wu.restore(model, r.d, y, t_hat, lam, a, kk)
                        m[f"{k}|{name}|a{a}"] = wu.metrics(sc, to_uint8(x[0]), gt)
            rows.append(
                {
                    "cond": cond,
                    "stem": p.stem,
                    "true_len": true_len,
                    "est_len": est_len,
                    "true_deg": deg,
                    "est_deg": est_deg,
                    "ang_err": ang_err,
                    "m": m,
                }
            )
        print(f"  {cond} 完了（{len(paths)} 枚）", flush=True)
    return rows


def report(rows: list[dict], smoke: bool) -> str:
    L = [
        "# 動きボケの PSF を推定して RL-DC に使う（2026-11-29）",
        "",
        "EDD2020 の動きボケ（derived/blur_mismatch、各 40 枚）。予測ネットワークはガウシアンで学習したもの。値は RL-DC なしとの差の平均",
        "（PSNR・相関（中）・FRC（中）は大きいほど、LPIPS・GMSD・無関係（中・高）は小さいほど良い）。",
        "",
        "## 推定の精度（§26 の動きボケ版の推定ネットワーク）",
        "",
        "| 条件 | 真の長さ | 推定した長さ（平均 ± 標準偏差） | 向きの誤差の中央値 | 向きの誤差 10° 以内の割合 |",
        "|---|---|---|---|---|",
    ]
    for cond in CONDS:
        rs = [r for r in rows if r["cond"] == cond]
        el = np.array([r["est_len"] for r in rs])
        ae = np.array([r["ang_err"] for r in rs])
        L.append(
            f"| {cond} | {rs[0]['true_len']:.0f} | {el.mean():.2f} ± {el.std():.2f} | {np.median(ae):.1f}° | {np.mean(ae <= 10) * 100:.0f} % |"
        )
    L.append("")
    for k in jt.PRED:
        L += [
            f"## {jt.PRED[k]}",
            "",
            "| 条件 | RL-DC の PSF | α | PSNR | LPIPS | GMSD | 相関（中） | 無関係（中） | 無関係（高） | FRC（中） |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for cond in CONDS:
            rs = [r for r in rows if r["cond"] == cond]
            for name, lab in (
                ("gauss", "等方ガウシアン（今）"),
                ("motion_est", "推定した動き"),
                ("motion_true", "真の動き"),
            ):
                for a in (0.1, 0.5):
                    mean = {
                        mk: float(
                            np.mean(
                                [
                                    r["m"][f"{k}|{name}|a{a}"][mk] - r["m"][f"{k}|none"][mk]
                                    for r in rs
                                ]
                            )
                        )
                        for mk in KEYS
                    }
                    L.append(f"| {cond} | {lab} | {a} | {wu.fmt(mean)} |")
        L.append("")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rows = evaluate(a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"per_image{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(rows, ensure_ascii=False), "utf-8"
    )
    print(report(rows, a.smoke))


if __name__ == "__main__":
    main()
