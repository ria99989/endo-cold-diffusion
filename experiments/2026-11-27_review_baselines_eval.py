"""査読への対応で加えた比較手法を、ジャーナルの表 2〜4 と同じ画像・同じ評価で比べる（2026-11-27）。

加えた手法（学習は configs/*_trainsplit.yaml、2026-11-27）:
  InDI（5・50 ステップ）、RDDM（5・50 ステップ、シード 0）、知覚的な損失の NAFNet（L1 ＋ 0.1·LPIPS）、
  幅 72 の NAFNet（計算量 約 5 倍）、
  劣化画像から始める条件付き DDPM（ボケ画像に時刻 t0 の雑音を足してから DDIM 5 ステップ。t0 = 250・500、シード 0）。
比べる相手として、提案手法（2 つの予測ネットワーク）・NAFNet・Restormer・条件付き DDPM 5・50 ステップも同じ実行で出し直す。

テスト集合・評価（中央 84×84 の PSNR・SSIM・LPIPS）は experiments/2026-10-17_journal_tables.py と同じ。
画像ごとの値も保存し、提案手法との差をウィルコクソンの符号順位検定（両側、Holm で補正）で調べる。
乱数を使う手法は、1 枚ずつ（バッチ 1）、画像ごとにシード 0 の generator で復元する（バッチの組み方に依存しない）。

実行:
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-27_review_baselines_eval.py --smoke
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-27_review_baselines_eval.py
  python experiments/2026-11-27_review_baselines_eval.py --report
出力: results/review_baselines/{result,per_image}{,_smoke}.json、results/review_baselines_2026-11-27.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.ddpm import ConditionalDDPM  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.fewstep import RDDM, indi_sample  # noqa: E402
from deblur.models import build_model  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "journal_tables", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc, hc, cd = jt.tc, jt.hc, jt.cd

OUT_DIR = ROOT / "results/review_baselines"
REPORT = ROOT / "results/review_baselines_2026-11-27.md"
BORDER = jt.BORDER
RUNS = {
    "indi": "indi_nafnet_trainsplit",
    "rddm": "rddm_nafnet_trainsplit",
    "perceptual": "nafnet_perceptual_trainsplit",
    "wide": "nafnet_wide_trainsplit",
}
METHODS = {
    "input": "ボケ入力",
    "nafnet": "NAFNet（直接回帰）",
    "restormer": "Restormer（直接回帰）",
    "wide": "幅 72 の NAFNet（計算量 約 5 倍）",
    "perceptual": "NAFNet（L1 ＋ LPIPS）",
    "ddpm5": "条件付き DDPM 5 ステップ",
    "ddpm50": "条件付き DDPM 50 ステップ",
    "ddpm_init250": "劣化画像から始める DDPM（t0 = 250、5 ステップ）",
    "ddpm_init500": "劣化画像から始める DDPM（t0 = 500、5 ステップ）",
    "indi5": "InDI 5 ステップ",
    "indi50": "InDI 50 ステップ",
    "rddm5": "RDDM 5 ステップ",
    "rddm50": "RDDM 50 ステップ",
    "unet_v2": "提案手法（改良 TransUNet）",
    "tcnaf_indep": "提案手法（時刻条件付き NAFNet）",
}
PM = ("unet_v2", "tcnaf_indep")


def find_run(name: str) -> Path:
    runs = sorted(p for p in (ROOT / "runs").glob(f"*_{name}") if "smoke" not in p.name)
    if not runs:
        raise FileNotFoundError(name)
    return runs[-1]


def load_run(name: str, dev: str) -> tuple[torch.nn.Module, Path]:
    run = find_run(name)
    cfg = load_config(run / "config.yaml")
    model = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    ck = run / "checkpoints" / ("ema_last.pt" if cfg.train.ema_decay > 0 else "last.pt")
    model.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
    return model, ck


@torch.no_grad()
def ddpm_from_degraded(
    dd: ConditionalDDPM, model, y: torch.Tensor, t0: int, steps: int, g: torch.Generator
) -> torch.Tensor:
    """ボケ画像 y に時刻 t0 の雑音を足した状態から、DDIM（η=0）で steps 段（SDEdit と同じ始め方）。"""
    eps = torch.randn(y.shape, generator=g, device="cpu").to(y.device)
    ab0 = dd._ab(torch.full((y.shape[0],), t0, dtype=torch.long, device=y.device))
    x = ab0.sqrt() * y + (1 - ab0).sqrt() * eps
    ts = list(dict.fromkeys(torch.linspace(t0, 0, steps).round().long().tolist()))
    x0 = x
    for i, t_idx in enumerate(ts):
        t = torch.full((y.shape[0],), t_idx, dtype=torch.long, device=y.device)
        ab = dd._ab(t)
        e = model(torch.cat([x, y], dim=1), t)
        x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
        if i == len(ts) - 1:
            break
        ab_prev = dd._ab(torch.full_like(t, ts[i + 1]))
        e = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
    return x0


class Runner:
    def __init__(self, dev: str) -> None:
        self.dev = dev
        self.base = jt.Runner(dev)  # 提案手法・NAFNet・Restormer・条件付き DDPM（表 2 と同じ重み）
        self.new = {k: load_run(v, dev) for k, v in RUNS.items()}
        self.rddm = RDDM(
            load_config(find_run(RUNS["rddm"]) / "config.yaml").diffusion.ddpm_timesteps, dev
        )
        self.meta = {
            **self.base.r.meta,
            "new": {k: str(v[1].relative_to(ROOT)) for k, v in self.new.items()},
        }

    def fns(self) -> dict:
        r, n = self.base.r, self.new
        g = lambda: cd.gen(0)  # noqa: E731
        return {
            "input": lambda y: y,
            "nafnet": lambda y: r.models["nafnet"][0](y),
            "restormer": lambda y: r.models["restormer"][0](y),
            "wide": lambda y: n["wide"][0](y),
            "perceptual": lambda y: n["perceptual"][0](y),
            "ddpm5": lambda y: r.dd.sample(r.ddpm, y, 5, g()),
            "ddpm50": lambda y: r.dd.sample(r.ddpm, y, 50, g()),
            "ddpm_init250": lambda y: ddpm_from_degraded(r.dd, r.ddpm, y, 250, 5, g()),
            "ddpm_init500": lambda y: ddpm_from_degraded(r.dd, r.ddpm, y, 500, 5, g()),
            "indi5": lambda y: indi_sample(n["indi"][0], y, 5),
            "indi50": lambda y: indi_sample(n["indi"][0], y, 50),
            "rddm5": lambda y: self.rddm.sample(n["rddm"][0], y, 5, g()),
            "rddm50": lambda y: self.rddm.sample(n["rddm"][0], y, 50, g()),
            "unet_v2": lambda y: self.pm("unet_v2", y),
            "tcnaf_indep": lambda y: self.pm("tcnaf_indep", y),
        }

    def pm(self, key: str, y: torch.Tensor) -> torch.Tensor:
        t_hat, n_hat = self.base.r.est.estimate(y, tc.T)
        return self.base.final(key, y, int(t_hat[0]), float(n_hat[0]))

    @torch.no_grad()
    def run(self, y: torch.Tensor) -> dict:
        return {k: to_uint8(fn(y)[0]) for k, fn in self.fns().items()}

    @torch.no_grad()
    def timing(self, paths: list[Path], n: int, warm: int) -> dict[str, float]:
        res = {}
        for k, fn in self.fns().items():
            if k == "input":
                continue
            ts = []
            for i, p in enumerate(paths[: n + warm]):
                y = load_image(p, 100).unsqueeze(0).to(self.dev)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(y)
                torch.cuda.synchronize()
                if i >= warm:
                    ts.append(time.perf_counter() - t0)
            res[k] = float(np.mean(ts))
            print(f"  時間 {k}: {res[k]:.3f} s", flush=True)
        return res


def evaluate(dev: str, smoke: bool) -> None:
    run = Runner(dev)
    sc = tc.Scorer(dev)
    c = slice(BORDER, -BORDER)
    n_img: dict[str, int] = {}
    for sname, paths, _sig, _noise in jt.test_sets():
        paths = paths[: 2 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            for k, img in run.run(y).items():
                sc.add((sname, k), gt[c, c], img[c, c])
        n_img[sname] = len(paths)
        print(f"  {sname} 完了（{len(paths)} 枚）", flush=True)
    sfx = "_smoke" if smoke else ""
    per = {f"{s}|{k}": v for (s, k), v in sc.acc.items()}
    res = {
        "meta": run.meta,
        "border": BORDER,
        "n": n_img,
        "metrics": {f"{s}|{k}": v for (s, k), v in sc.means().items()},
        "time": run.timing(jt.test_sets()[0][1], n=3 if smoke else 50, warm=1 if smoke else 5),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"result{sfx}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), "utf-8"
    )
    (OUT_DIR / f"per_image{sfx}.json").write_text(json.dumps(per, ensure_ascii=False), "utf-8")


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, ps[j] * (len(ps) - i)))
        out[j] = run
    return out


def report(smoke: bool) -> None:
    sfx = "_smoke" if smoke else ""
    r = json.loads((OUT_DIR / f"result{sfx}.json").read_text("utf-8"))
    per = json.loads((OUT_DIR / f"per_image{sfx}.json").read_text("utf-8"))
    m, t = r["metrics"], r["time"]
    L = [
        "# 査読への対応で加えた比較手法（2026-11-27）",
        "",
        f"中央 {100 - 2 * BORDER}×{100 - 2 * BORDER} の PSNR [dB] / SSIM / LPIPS。時間は EDD2020 の 50 枚で 1 枚ずつ（推定を含む、RTX 4060 Ti）。",
        "乱数を使う手法はシード 0。p は提案手法（時刻条件付き NAFNet）との差のウィルコクソンの符号順位検定（両側、集合ごとに Holm で補正）。",
        f"重み: {json.dumps(r['meta']['new'], ensure_ascii=False)}",
        "",
    ]
    for sname, n in r["n"].items():
        L += [
            f"## {sname}（{n} 枚）",
            "",
            "| 方法 | PSNR | SSIM | LPIPS | 時間 [s] | p（PSNR） | p（LPIPS） |",
            "|---|---|---|---|---|---|---|",
        ]
        ref = per.get(f"{sname}|tcnaf_indep")
        keys = [k for k in METHODS if f"{sname}|{k}" in m]
        ps_p, ps_l = [], []
        for k in keys:
            a = per[f"{sname}|{k}"]
            if k == "tcnaf_indep" or ref is None or len(a[0]) < 6:
                ps_p.append(math.nan)
                ps_l.append(math.nan)
                continue
            ps_p.append(float(wilcoxon(np.array(a[0]) - ref[0]).pvalue))
            ps_l.append(float(wilcoxon(np.array(a[2]) - ref[2]).pvalue))
        ok = [i for i, p in enumerate(ps_p) if not math.isnan(p)]
        hp, hl = holm([ps_p[i] for i in ok]), holm([ps_l[i] for i in ok])
        for i, j in enumerate(ok):
            ps_p[j], ps_l[j] = hp[i], hl[i]
        best_l = min(m[f"{sname}|{k}"][2] for k in keys if k != "input")
        for k, pp, pl in zip(keys, ps_p, ps_l, strict=True):
            v = m[f"{sname}|{k}"]
            lp = f"**{v[2]:.4f}**" if v[2] == best_l else f"{v[2]:.4f}"
            f = lambda p: "–" if math.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")  # noqa: E731
            tt = f"{t[k]:.3f}" if k in t else "–"
            L.append(
                f"| {METHODS[k]} | {v[0]:.2f} | {v[1]:.4f} | {lp} | {tt} | {f(pp)} | {f(pl)} |"
            )
        L.append("")
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text("\n".join(L) + "\n", "utf-8")
    print("\n".join(L[:40]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        evaluate("cuda", a.smoke)
    report(a.smoke)


if __name__ == "__main__":
    main()
