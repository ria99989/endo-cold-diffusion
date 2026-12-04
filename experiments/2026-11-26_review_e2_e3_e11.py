"""査読への対応の E2・E3・E11（ジャーナル、2026-11-26）。

E2（査読者 2 の A1(c)、査読者 3 の M5・M6、査読者 1 の 4）: 時刻のずれの感度。
  推定した t̂ に δ ∈ {0, ±2, ±5, ±10, ±20} を足して（0〜T−1 に切る）提案手法で復元する。RL-DC の PSF・使うかの判断も
  ずらした時刻のもの（推定がずれたときと同じ状況）。ボケ σ=1.0・1.5・2.0 の各 40 枚（雑音 0.02）。
  あわせて推定器の誤差（t̂ − t_true、σ̂ − σ）の分布を記録する。
E3（査読者 3 の M5・質問 4、査読者 1 の 4）: 学習の最大（σ=2.0）を超えるボケ σ=2.5・3.0（雑音 0.02）。
  EDD2020 の 97 枚（splits/edd_sweep.txt、雑音の集合と同じ画像）。劣化画像は deblur.degrade で作った
  derived/edd_sigma{2.5,3.0}_noise0.02。比較: 入力、真の PSF の RL 法（20 回）、NAFNet・Restormer（直接回帰）、
  条件付き DDPM 5・50 ステップ、各予測ネットワークの Cold Diffusion（λ=1）と提案手法。σ=2.0 の 97 枚も同じ手順で並べる。
E11（査読者 1 の 4）: RL-DC の RL 法を、ガウスノイズの最尤推定に対応する Landweber 法に置き換える。
  x ← x + μ·H(y − Hx)（[0,1] の尺度、μ=1、10 回。ガウシアンは対称なので Hᵀ=H）。混ぜる重み α・使う条件（σ̂ ≥ s0）・
  最後のステップを外すのは RL-DC と同じ。主な集合 386 枚、雑音 0.05 の 97 枚、σ=0.75・2.0 の各 40 枚。

評価: 表 2・3 と同じ中央 84×84 の PSNR・SSIM・LPIPS。学習し直した重み（DEBLUR_TRAIN_SPLIT=1）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-26_review_e2_e3_e11.py [--part e2|e3|e11] [--smoke]
出力: results/review_e2_e3_e11/{e2,e3,e11}.json、results/review_e2_e3_e11_2026-11-26.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み）"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc, ri, nf, cd = jt.tc, jt.ri, jt.nf, jt.cd

OUT = ROOT / "results/review_e2_e3_e11"
REPORT = ROOT / "results/review_e2_e3_e11_2026-11-26.md"
OFFSETS = (-20, -10, -5, -2, 0, 2, 5, 10, 20)
E2_SIGMAS = ("1.0", "1.5", "2.0")
E3_SIGMAS = ("2.0", "2.5", "3.0")
LW_MU = 1.0


def landweber(self, pred_x0, x_blurry, iterations, alpha, psf_t=None):
    """apply_richardson_lucy と同じ呼び方の Landweber 版（[0,1] の尺度、ガウスノイズの最尤推定の勾配降下）。"""
    x_k = (pred_x0 + 1.0) / 2.0
    y = (x_blurry + 1.0) / 2.0
    t_psf = self.num_timesteps - 1 if psf_t is None else psf_t
    tt = torch.full((x_blurry.shape[0],), t_psf, dtype=torch.long, device=self.device)
    for _ in range(iterations):
        x_k = x_k + LW_MU * self.blur(y - self.blur(x_k, tt), tt)
    return (1.0 - alpha) * pred_x0 + alpha * (x_k * 2.0 - 1.0)


class Ctx:
    def __init__(self, dev: str) -> None:
        self.run = jt.Runner(dev)
        self.dev = dev
        self.sc = tc.Scorer(dev)
        self.c = slice(jt.BORDER, -jt.BORDER)
        # Landweber 版の拡散（RL-DC の呼び出しだけを差し替える）
        self.d_lw = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)
        self.d_lw.apply_richardson_lucy = types.MethodType(landweber, self.d_lw)

    def add(self, key, gt, img) -> None:
        self.sc.add(key, gt[self.c, self.c], img[self.c, self.c])

    def estimate(self, y):
        t_hat, n_hat = self.run.r.est.estimate(y, tc.T)
        return int(t_hat[0]), float(n_hat[0]), n_hat

    def proposed(self, key, y, t_idx: int, n: float, n_hat, d=None, rl=True):
        """提案手法（t_idx から始める）。rl=False なら RL-DC なし・λ=1（元の Cold Diffusion）。"""
        r = self.run.r
        d = d or r.d
        model = r.models[key][0]
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        if not rl:
            return ri.restore(model, d, y, t_idx, s_tot, 1.0, "RL-DC なし")[0]
        lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
        on = float(r.d.sigmas[t_idx]) >= nf.S0[key]
        variant = f"最後は外す（α={nf.ALPHAS[key]}）" if on else "RL-DC なし"
        return ri.restore(model, d, y, t_idx, s_tot, lam, variant)[0]


@torch.no_grad()
def e2(ctx: Ctx, smoke: bool) -> dict:
    err: dict[str, list] = {}
    for s in E2_SIGMAS:
        paths = sorted((ROOT / f"derived/blind_edd_sigma{s}_noise0.02").glob("*.png"))
        paths = paths[: 2 if smoke else None]
        t_true = ctx.run.sigma_to_t(float(s))
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(ctx.dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n, n_hat = ctx.estimate(y)
            err.setdefault(s, []).append(
                [t_hat - t_true, float(ctx.run.r.d.sigmas[t_hat]) - float(s)]
            )
            for k in jt.PRED:
                for dlt in OFFSETS:
                    t_idx = int(np.clip(t_hat + dlt, 0, tc.T - 1))
                    ctx.add(
                        (f"σ={s}", k, dlt), gt, to_uint8(ctx.proposed(k, y, t_idx, n, n_hat)[0])
                    )
        print(f"  E2 σ={s} 完了（{len(paths)} 枚）", flush=True)
    m = {f"{s}|{k}|{dl}": v for (s, k, dl), v in ctx.sc.means().items()}
    e = {
        s: {
            "t_err_mean": float(np.mean([a for a, _ in v])),
            "t_mae": float(np.mean([abs(a) for a, _ in v])),
            "t_err_hist": {
                str(x): int(c) for x, c in zip(*np.unique([a for a, _ in v], return_counts=True))
            },
            "sigma_mae": float(np.mean([abs(b) for _, b in v])),
        }
        for s, v in err.items()
    }
    ctx.sc.acc.clear()
    return {"metrics": m, "estimator_error": e, "offsets": OFFSETS}


@torch.no_grad()
def e3(ctx: Ctx, smoke: bool) -> dict:
    r = ctx.run.r
    est_sig: dict[str, list[float]] = {}
    for s in E3_SIGMAS:
        paths = read_file_list(
            ROOT / f"derived/edd_sigma{s}_noise0.02", ROOT / "splits/edd_sweep.txt"
        )
        paths = paths[: 2 if smoke else None]
        d_true = BlurringDiffusion(
            float(s), float(s), 1, device=ctx.dev
        )  # 真の σ の PSF（古典 RL 用）
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(ctx.dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n, n_hat = ctx.estimate(y)
            est_sig.setdefault(s, []).append(float(r.d.sigmas[t_hat]))
            outs = {
                "input": y,
                "rl_true": d_true.apply_richardson_lucy(y, y, jt.RL_ITERS, 1.0, psf_t=0),
                "nafnet": r.models["nafnet"][0](y),
                "restormer": r.models["restormer"][0](y),
                "ddpm5": r.dd.sample(r.ddpm, y, 5, cd.gen(0)),
                "ddpm50": r.dd.sample(r.ddpm, y, 50, cd.gen(0)),
            }
            for k in jt.PRED:
                outs[f"{k}_cold"] = ctx.proposed(k, y, t_hat, n, n_hat, rl=False)
                outs[k] = ctx.proposed(k, y, t_hat, n, n_hat)
            for k, v in outs.items():
                ctx.add((f"σ={s}", k), gt, to_uint8(v[0]))
        print(f"  E3 σ={s} 完了（{len(paths)} 枚）", flush=True)
    m = {f"{s}|{k}": v for (s, k), v in ctx.sc.means().items()}
    ctx.sc.acc.clear()
    return {
        "metrics": m,
        "sigma_hat": {
            s: {
                "mean": float(np.mean(v)),
                "max": float(np.max(v)),
                "frac_at_max": float(np.mean(np.isclose(v, 2.0))),
            }
            for s, v in est_sig.items()
        },
    }


@torch.no_grad()
def e11(ctx: Ctx, smoke: bool) -> dict:
    sets = [
        x
        for x in jt.test_sets()
        if x[0] == tc_main_name()
        or x[0].startswith("雑音 0.05")
        or x[0] in ("ボケ σ=0.75", "ボケ σ=2.0")
    ]
    for sname, paths, _sig, _noise in sets:
        paths = paths[: 2 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(ctx.dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n, n_hat = ctx.estimate(y)
            for k in jt.PRED:
                model = ctx.run.r.models[k][0]
                s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
                lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
                none = ri.restore(model, ctx.run.r.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
                ctx.add((sname, k, "DC なし"), gt, to_uint8(none[0]))
                ctx.add(
                    (sname, k, "RL（提案）"), gt, to_uint8(ctx.proposed(k, y, t_hat, n, n_hat)[0])
                )
                ctx.add(
                    (sname, k, "Landweber"),
                    gt,
                    to_uint8(ctx.proposed(k, y, t_hat, n, n_hat, d=ctx.d_lw)[0]),
                )
        print(f"  E11 {sname} 完了（{len(paths)} 枚）", flush=True)
    m = {f"{s}|{k}|{v}": x for (s, k, v), x in ctx.sc.means().items()}
    ctx.sc.acc.clear()
    return {"metrics": m, "mu": LW_MU}


def tc_main_name() -> str:
    return jt.hc.MAIN


def fmt(v) -> str:
    return f"{v[0]:.2f} / {v[1]:.4f} / {v[2]:.4f}"


def report() -> str:
    L = [
        "# 査読への対応 E2・E3・E11（2026-11-26）\n",
        "PSNR [dB] / SSIM / LPIPS（中央 84×84）。学習し直した重み。\n",
    ]
    p = OUT / "e2.json"
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))
        L.append("## E2: 推定した時刻のずれ δ の感度（提案手法、各 40 枚、雑音 0.02）\n")
        L.append("δ は学習のスケジュールの区間（Δσ ≈ 0.040）の数。正は強いボケの側にずらす。\n")
        for s in E2_SIGMAS:
            e = r["estimator_error"].get(s)
            if e:
                L.append(
                    f"- σ={s}: 推定器の t̂ − t の平均 {e['t_err_mean']:+.2f}、平均絶対値 {e['t_mae']:.2f} 区間、σ の平均絶対誤差 {e['sigma_mae']:.3f}、分布 {e['t_err_hist']}"
                )
        L.append("")
        for k, name in jt.PRED.items():
            L.append(f"### {name}\n")
            L.append("| δ | " + " | ".join(f"σ={s}" for s in E2_SIGMAS) + " |")
            L.append("|---" * (len(E2_SIGMAS) + 1) + "|")
            for dl in OFFSETS:
                L.append(
                    f"| {dl:+d} | "
                    + " | ".join(
                        fmt(r["metrics"][f"σ={s}|{k}|{dl}"])
                        if f"σ={s}|{k}|{dl}" in r["metrics"]
                        else "–"
                        for s in E2_SIGMAS
                    )
                    + " |"
                )
            L.append("")
    p = OUT / "e3.json"
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))
        L.append("## E3: 学習の最大を超えるボケ（97 枚、雑音 0.02）\n")
        for s, v in r["sigma_hat"].items():
            L.append(
                f"- σ={s}: 推定 σ̂ の平均 {v['mean']:.3f}、最大 {v['max']:.3f}、σ̂ が上限 2.0 に張り付いた割合 {v['frac_at_max'] * 100:.0f}%"
            )
        L.append("")
        names = {
            **{k: v[0] for k, v in jt.BASE.items()},
            **{f"{k}_cold": f"{n}: Cold Diffusion（λ=1）" for k, n in jt.PRED.items()},
            **{k: f"{n}: 提案手法" for k, n in jt.PRED.items()},
        }
        L.append("| 方法 | " + " | ".join(f"σ={s}" for s in E3_SIGMAS) + " |")
        L.append("|---" * (len(E3_SIGMAS) + 1) + "|")
        for k, name in names.items():
            L.append(
                f"| {name} | "
                + " | ".join(
                    fmt(r["metrics"][f"σ={s}|{k}"]) if f"σ={s}|{k}" in r["metrics"] else "–"
                    for s in E3_SIGMAS
                )
                + " |"
            )
        L.append("")
    p = OUT / "e11.json"
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))
        L.append(
            f"## E11: データ整合の RL 法を Landweber 法に置き換える（μ={r['mu']}、10 回、α・s0 は RL-DC と同じ）\n"
        )
        sets = sorted({k.split("|")[0] for k in r["metrics"]})
        for k, name in jt.PRED.items():
            L.append(f"### {name}\n")
            L.append("| 集合 | DC なし | RL（提案） | Landweber |")
            L.append("|---|---|---|---|")
            for s in sets:
                L.append(
                    f"| {s} | "
                    + " | ".join(
                        fmt(r["metrics"][f"{s}|{k}|{v}"])
                        for v in ("DC なし", "RL（提案）", "Landweber")
                    )
                    + " |"
                )
            L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e2", "e3", "e11", "all"), default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ctx = Ctx(dev)
        for name, fn in (("e2", e2), ("e3", e3), ("e11", e11)):
            if a.part in (name, "all"):
                res = fn(ctx, a.smoke)
                out = OUT / (f"{name}_smoke.json" if a.smoke else f"{name}.json")
                out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = report()
    if not a.smoke:
        REPORT.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
