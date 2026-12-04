"""RL-DC が役に立つのは、予測ネットワークが観測を説明しきれないときか（2026-11-28、ユーザーの依頼）。

背景: §65・§67・§68 では、予測はすでに観測と雑音の範囲で合っており（観測との差 / 雑音 0.97〜0.98）、RL-DC は
正解に沿った細部より多くの無関係な成分を足した。ユーザーの仮説は「予測が観測と合わないときは、RL-DC の効果が強くなる」。
§65 の画像ごとの値では逆だったが、そこで「合わない」のは想定外の雑音や PSF の違いが原因で、予測の誤りではなかった。
そこで、予測の誤りで観測と合わない場合を 2 つの方法で作って調べる。

A. 予測ネットワークを弱くする（val、学習の範囲の 4 集合と σ = 3.0、各 20 枚）
   学習の途中の重み（epoch 0・10・20・50）を使う。RL-DC なし（C）と、全ての画像に RL-DC（最後以外、N = 10、α = 0.1・0.5）を比べ、
   RL-DC なしの出力の「観測との差 / 推定した雑音」と、RL-DC の効果の関係を見る。
B. 予測ネットワークが苦手なボケで、RL 法の PSF をそのボケに合わせる（EDD2020 の学習にないボケ 40 枚ずつ、derived/blur_mismatch）
   縦横で違うガウシアン（2.0, 0.75）・（1.5, 1.0）と、動きボケ 5・9・13 画素、参考に等方 σ = 1.5。
   RL-DC の PSF を (a) 今の推定した等方ガウシアン、(b) 真の PSF（劣化に使ったカーネル。experiments/2026-10-04_blur_mismatch.py の
   make_kernel で画像名から再現できる）にして比べる。(b) は PSF を正しく推定できた場合の上限。テスト画像だが、値は選ばない（上限の確認だけ）。
指標: PSNR・LPIPS（中央 84×84）、相関（中）・無関係（中・高）・FRC（中）（§65 と同じ）、GMSD。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-28_rldc_when_useful.py [--smoke] [--report]
出力: results/rldc_when_useful/{a,b}{,_smoke}.json、results/rldc_when_useful_2026-11-28{,_smoke}.md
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
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み）"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sw = _load("rldc_sweep", "2026-11-28_rldc_sweep.py")
bm = sw.bm
rm, jt, tc, ri = sw.rm, sw.jt, sw.tc, sw.ri

OUT = ROOT / "results/rldc_when_useful"
REPORT = ROOT / "results/rldc_when_useful_2026-11-28.md"
B = jt.BORDER
EPS = 1e-6
N_RL = 10
EPOCHS = ("epoch_000", "epoch_010", "epoch_020", "last")
RUNS = {"unet_v2": "cold_unet_v2_trainsplit", "tcnaf_indep": "cold_nafnet_indep_trainsplit"}
MISMATCH = ("iso1.5", "aniso2.0_0.75", "aniso1.5_1.0", "motion5", "motion9", "motion13")


def find_run(name: str) -> Path:
    return sorted(p for p in (ROOT / "runs").glob(f"*_{name}") if "smoke" not in p.name)[-1]


def load_pred(key: str, ck: str, dev: str):
    run = find_run(RUNS[key])
    cfg = load_config(run / "config.yaml")
    m = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    m.load_state_dict(torch.load(run / f"checkpoints/{ck}.pt", map_location=dev, weights_only=True))
    return m


def rl_kernel(x0: torch.Tensor, y: torch.Tensor, k: torch.Tensor, n: int) -> torch.Tensor:
    """任意の PSF k（(1,1,K,K)、和 1）で RL 法を n 回（[0,1] 尺度、reflect パディング。劣化と同じ畳み込み）。"""
    p = k.shape[-1] // 2
    kf = torch.flip(k, dims=(-2, -1))

    def conv(a, kk):
        return F.conv2d(F.pad(a, (p, p, p, p), mode="reflect"), kk)

    xk = torch.clamp((x0 + 1) / 2, min=EPS)
    y01 = torch.clamp((y + 1) / 2, min=EPS)
    for _ in range(n):
        xk = xk * conv(y01 / torch.clamp(conv(xk, k), min=EPS), kf)
    return xk * 2 - 1


@torch.no_grad()
def restore(
    model, d, y, t_hat: int, carry, alpha: float, kernel: torch.Tensor | None
) -> torch.Tensor:
    """5 ステップの逆過程に、最後以外の全てのステップで RL-DC（α、N=10）。kernel が None なら推定した等方ガウシアン。"""
    steps = d.step_schedule(d.num_timesteps, ri.STEPS, t_hat)
    x = y
    for k, t_idx in enumerate(steps):
        last = k == len(steps) - 1
        t = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=x.device)
        x0 = model(x, t)
        s = torch.quantile(x0.abs().view(x0.shape[0], -1), 0.99, dim=1, keepdim=True)[0]
        s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
        x0 = torch.clamp(x0, -s, s) / s
        if not last and alpha > 0:
            if kernel is None:
                x0 = d.apply_richardson_lucy(x0, y, N_RL, alpha, psf_t=t_hat)
            else:
                x0 = (1 - alpha) * x0 + alpha * rl_kernel(x0, y, kernel, N_RL)
        if last:
            return x0
        t_next = torch.full_like(t, steps[k + 1])
        x = d.blur(x0, t_next) + carry * (x - d.blur(x0, t))
    return x


def metrics(sc, u8: np.ndarray, gt: np.ndarray) -> dict:
    c = slice(B, -B)
    img = u8.astype(np.float64)
    sc.acc.clear()
    sc.add("x", gt[c, c].astype(np.uint8), u8[c, c])
    return {
        "psnr": sc.acc["x"][0][0],
        "lpips": sc.acc["x"][2][0],
        **rm.band_stats(img, gt),
        "gmsd": rm.gmsd(img[c, c], gt[c, c]),
    }


def consist(d, x: torch.Tensor, y: torch.Tensor, t_hat: int, s_tot: float) -> float:
    tt = torch.full((1,), t_hat, dtype=torch.long, device=x.device)
    c = slice(B, -B)
    return float((d.blur(x, tt) - y)[0, 0, c, c].pow(2).mean().sqrt()) / s_tot


@torch.no_grad()
def run_a(smoke: bool, dev: str) -> list[dict]:
    r = jt.Runner(dev).r
    sc = tc.Scorer(dev)
    preds = {(k, e): load_pred(k, e, dev) for k in RUNS for e in EPOCHS}
    sets = [s for s in sw.val_sets() if s[0] == "学習の範囲" or s[1] == "gauss3.0"]
    rows = []
    for _g, name, paths in sets:
        for p in paths[: 2 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.VAL_GT / f"{p.stem}.jpg", (100, 100)).astype(np.float64)
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            m = {}
            for (k, e), model in preds.items():
                for a in (0.0, 0.1, 0.5):
                    x = restore(model, r.d, y, t_hat, lam, a, None)
                    v = metrics(sc, to_uint8(x[0]), gt)
                    if a == 0.0:
                        v["consist"] = consist(r.d, x.clamp(-1, 1), y, t_hat, s_tot)
                    m[f"{k}|{e}|a{a}"] = v
            rows.append({"set": name, "stem": p.stem, "m": m})
        print(f"  A {name} 完了", flush=True)
    return rows


@torch.no_grad()
def run_b(smoke: bool, dev: str) -> list[dict]:
    r = jt.Runner(dev).r
    sc = tc.Scorer(dev)
    rows = []
    for cond in MISMATCH:
        paths = sorted((ROOT / "derived/blur_mismatch" / cond).glob("*.png"))[
            : 2 if smoke else None
        ]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100)).astype(np.float64)
            kern, _deg = bm.make_kernel(cond, p.stem)
            kt = torch.from_numpy(kern).float()[None, None].to(dev)
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat = int(t_hat[0])
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            m = {}
            for k in jt.PRED:
                model = r.models[k][0]
                for a in (0.0, 0.1, 0.5, 1.0):
                    for psf, kk in (("est", None), ("true", kt)):
                        if a == 0.0 and psf == "true":
                            continue
                        x = restore(model, r.d, y, t_hat, lam, a, kk)
                        m[f"{k}|{psf}|a{a}"] = metrics(sc, to_uint8(x[0]), gt)
            rows.append({"cond": cond, "stem": p.stem, "m": m})
        print(f"  B {cond} 完了", flush=True)
    return rows


KEYS = ("psnr", "lpips", "gmsd", "corr_mid", "unc_mid", "unc_high", "frc_mid")


def fmt(d: dict) -> str:
    return " | ".join(f"{d[k]:+.4f}" if k != "psnr" else f"{d[k]:+.2f}" for k in KEYS)


def report(a: list[dict], b: list[dict], smoke: bool) -> str:
    L = [
        "# RL-DC が役に立つのは予測が観測を説明しきれないときか（2026-11-28）",
        "",
        "値は RL-DC なしとの差の平均。PSNR・相関（中）・FRC（中）は大きいほど、LPIPS・GMSD・無関係（中・高）は小さいほど良い。",
        "",
        "## A. 予測ネットワークを弱くする（val、学習の範囲 4 集合＋σ = 3.0、全ての画像に RL-DC）",
        "",
    ]
    for k in RUNS:
        L += [
            f"### {jt.PRED[k]}",
            "",
            "| 重み | α | 観測との差 / 雑音（RL-DC なし） | RL-DC なしの LPIPS | PSNR | LPIPS | GMSD | 相関（中） | 無関係（中） | 無関係（高） | FRC（中） | ρ（観測との差, LPIPS の差） |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for e in EPOCHS:
            base = [r["m"][f"{k}|{e}|a0.0"] for r in a]
            cons = np.array([v["consist"] for v in base])
            for al in (0.1, 0.5):
                ds = [
                    {mk: r["m"][f"{k}|{e}|a{al}"][mk] - r["m"][f"{k}|{e}|a0.0"][mk] for mk in KEYS}
                    for r in a
                ]
                mean = {mk: float(np.mean([x[mk] for x in ds])) for mk in KEYS}
                rho = spearmanr(cons, [x["lpips"] for x in ds]).correlation
                L.append(
                    f"| {e} | {al} | {cons.mean():.3f} | {np.mean([v['lpips'] for v in base]):.4f} | {fmt(mean)} | {rho:+.2f} |"
                )
        L.append("")
    L += [
        "## B. 予測ネットワークが苦手なボケで、RL の PSF を合わせる（EDD2020、学習にないボケ、全ての画像に RL-DC）",
        "",
        "est = 推定した等方ガウシアン（今の RL-DC）、true = 劣化に使った真の PSF（PSF を正しく推定できた場合の上限）。",
        "",
    ]
    for k in jt.PRED:
        L += [
            f"### {jt.PRED[k]}",
            "",
            "| 条件 | PSF | α | PSNR | LPIPS | GMSD | 相関（中） | 無関係（中） | 無関係（高） | FRC（中） |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for cond in MISMATCH:
            rs = [r for r in b if r["cond"] == cond]
            for psf in ("est", "true"):
                for al in (0.1, 0.5, 1.0):
                    mean = {
                        mk: float(
                            np.mean(
                                [
                                    r["m"][f"{k}|{psf}|a{al}"][mk] - r["m"][f"{k}|est|a0.0"][mk]
                                    for r in rs
                                ]
                            )
                        )
                        for mk in KEYS
                    }
                    L.append(f"| {cond}（{len(rs)}） | {psf} | {al} | {fmt(mean)} |")
        L.append("")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    pa, pb = OUT / f"a{sfx}.json", OUT / f"b{sfx}.json"
    if a.report:
        ra, rb = json.loads(pa.read_text("utf-8")), json.loads(pb.read_text("utf-8"))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        rb = run_b(a.smoke, a.dev)
        pb.write_text(json.dumps(rb, ensure_ascii=False), "utf-8")
        ra = run_a(a.smoke, a.dev)
        pa.write_text(json.dumps(ra, ensure_ascii=False), "utf-8")
    print(report(ra, rb, a.smoke)[:4000])


if __name__ == "__main__":
    main()
