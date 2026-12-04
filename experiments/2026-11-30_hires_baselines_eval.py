"""高解像度・カラーで、査読への対応で加えた比較手法（InDI・RDDM）も含めて比べる（2026-11-30、研究メモ §83）。

§70 の比較（NAFNet・条件付き DDPM・元の Cold Diffusion・提案手法）に、高解像度で学習した InDI・RDDM（configs/{indi,rddm}_nafnet_color_hr256.yaml、20 エポック）を加える。
提案手法は、100×100 の設定（τ = 0.004、ボケの強さに応じた RL-DC）と、高解像度の val で選び直した設定（τ = 0.03、RL-DC なし、§71）の両方を出す。
Restormer は高解像度の学習に約 18 時間かかるので入れない（回答書に理由を書く）。
テスト・評価は hires_eval と同じ（derived/hr480/、480×480 をそのまま入れる、中央 400×400 の RGB で PSNR / SSIM / LPIPS）。乱数を使う手法はシード 0。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-30_hires_baselines_eval.py [--smoke]
出力: results/hires_baselines/per_image{,_smoke}.json、results/hires_baselines_2026-11-30{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.fewstep import RDDM, indi_sample  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "hires_eval", ROOT / "experiments/2026-11-29_hires_eval.py"
)
he = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(he)
ri, nf, cd = he.ri, he.nf, he.cd

OUT = ROOT / "results/hires_baselines"
REPORT = ROOT / "results/hires_baselines_2026-11-30.md"
METHODS = {
    "input": "ボケ入力",
    "nafnet": "NAFNet（直接回帰）",
    "ddpm5": "条件付き DDPM 5 ステップ",
    "ddpm50": "条件付き DDPM 50 ステップ",
    "indi5": "InDI 5 ステップ",
    "indi50": "InDI 50 ステップ",
    "rddm5": "RDDM 5 ステップ",
    "rddm50": "RDDM 50 ステップ",
    "unet_v2_cd": "元の Cold Diffusion（改良 TransUNet）",
    "unet_v2": "提案手法（改良 TransUNet、100×100 の設定）",
    "unet_v2_hr": "提案手法（改良 TransUNet、高解像度で選び直した設定）",
    "tcnaf_indep_cd": "元の Cold Diffusion（時刻条件付き NAFNet）",
    "tcnaf_indep": "提案手法（時刻条件付き NAFNet、100×100 の設定）",
    "tcnaf_indep_hr": "提案手法（時刻条件付き NAFNet、高解像度で選び直した設定）",
}
TAU_HR = 0.03


class Runner(he.Runner):
    def __init__(self, dev: str) -> None:
        super().__init__(dev)
        he.RUNS["indi"] = "indi_nafnet_color_hr256"
        he.RUNS["rddm"] = "rddm_nafnet_color_hr256"
        self.indi, _ = he.load("indi", dev)
        self.rddm_net, _ = he.load("rddm", dev)
        self.rddm = RDDM(
            load_config(he.find_run(he.RUNS["rddm"]) / "config.yaml").diffusion.ddpm_timesteps, dev
        )
        self.meta.update({"indi": he.RUNS["indi"], "rddm": he.RUNS["rddm"]})

    @torch.no_grad()
    def run_all(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.run(y, "full")
        for s in (5, 50):
            out[f"indi{s}"] = indi_sample(self.indi, y, s)
            out[f"rddm{s}"] = self.rddm.sample(self.rddm_net, y, s, cd.gen(0))
        t_hat, n = self.last["t_hat"], self.last["noise_hat"]
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(torch.tensor([n], device=self.dev), ri.STEPS, TAU_HR)
        for k in ("unet_v2", "tcnaf_indep"):
            out[f"{k}_hr"] = ri.restore(self.m[k][0], self.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
        return out


@torch.no_grad()
def evaluate(smoke: bool) -> dict:
    dev = "cuda"
    run = Runner(dev)
    sc = he.Scorer(dev)
    rows = []
    for s in he.TEST_SETS:
        paths = sorted((he.DATA / s / "blurry").glob("*.png"))[: 2 if smoke else None]
        for p in paths:
            y = he.load_rgb(p, dev)
            gt = np.asarray(Image.open(he.DATA / s / "gt" / p.name).convert("RGB"))
            rows.append(
                {
                    "set": s,
                    "stem": p.stem,
                    "m": {k: sc(gt, he.to_u8(v)) for k, v in run.run_all(y).items()},
                }
            )
        print(f"  {s} 完了（{len(paths)} 枚）", flush=True)
    # 1 枚の時間（そのまま入れる、推定を含む）
    tm = {}
    paths = sorted((he.DATA / "edd_main/blurry").glob("*.png"))[: 4 if smoke else 20]
    fns = {
        "indi5": lambda y: indi_sample(run.indi, y, 5),
        "indi50": lambda y: indi_sample(run.indi, y, 50),
        "rddm5": lambda y: run.rddm.sample(run.rddm_net, y, 5, cd.gen(0)),
        "rddm50": lambda y: run.rddm.sample(run.rddm_net, y, 50, cd.gen(0)),
    }
    for k, fn in fns.items():
        ts = []
        for i, p in enumerate(paths):
            y = he.load_rgb(p, dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(y)
            torch.cuda.synchronize()
            if i >= 2:
                ts.append(time.perf_counter() - t0)
        tm[k] = float(np.mean(ts))
    return {"meta": run.meta, "rows": rows, "time": tm}


def report(res: dict, smoke: bool) -> str:
    L = [
        "# 高解像度・カラー（480×480）で、加えた比較手法も含めた比較（2026-11-30、§83）",
        "",
        "中央 400×400 の RGB で PSNR [dB] / SSIM / LPIPS。学習は全て 256×256 の切り出しで 20 エポック。乱数を使う手法はシード 0。",
        "",
    ]
    for s in he.TEST_SETS:
        rs = [r for r in res["rows"] if r["set"] == s]
        best = min(np.mean([r["m"][k][2] for r in rs]) for k in METHODS if k != "input")
        L += [f"## {s}（{len(rs)} 枚）", "", "| 方法 | PSNR / SSIM / LPIPS |", "|---|---|"]
        for k, lab in METHODS.items():
            v = np.mean([r["m"][k] for r in rs], axis=0)
            lp = f"**{v[2]:.4f}**" if v[2] == best else f"{v[2]:.4f}"
            L.append(f"| {lab} | {v[0]:.2f} / {v[1]:.4f} / {lp} |")
        L.append("")
    L += ["## 1 枚の時間（480×480）", "", "| 方法 | 時間 [s] |", "|---|---|"]
    for k, t in res["time"].items():
        L.append(f"| {METHODS[k]} | {t:.3f} |")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = evaluate(a.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"per_image{'_smoke' if a.smoke else ''}.json").write_text(
        json.dumps(res, ensure_ascii=False), "utf-8"
    )
    print(report(res, a.smoke))


if __name__ == "__main__":
    main()
