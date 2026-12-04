"""RL-DC の改良（2026-10-09）。

背景: 改良したネットワーク（改良 TransUNet・時刻条件付き NAFNet）では、5 ステップの逆過程に RL-DC（α=0.5, N=10）を
足すと PSNR・LPIPS とも悪化する（results/tc_eval_2026-10-08.md）。仮説は「x̂0 がすでに観測と整合しているので、
RL 法の追加の反復はノイズへの当てはめになる」。

1) 診断: 観測との残差 ‖H x − y‖_rms を推定ノイズ量 σ_tot（ノイズ＋8bit 量子化）で割った比を、
   正解・1 回予測 x̂0・5 ステップの出力（RL-DC なし／あり）で測る。正解は ≈1 になるはず（順モデルの確認）。
2) 改良版の RL-DC（再学習なし。5 ステップ、t̂ と雑音は推定NW（案 3）、λ は 1 と推定NW）:
   - 最後は外す: 途中のステップだけ α=0.5、最後のステップは RL-DC なし
   - 不一致原理: 各ステップの RL 反復を、残差が c·σ_tot 以下になった時点で止める（最大 N=10）
   - 帯域制限: RL の補正量 Δ = RL(x̂0) − x̂0 に Wiener 型の重み H²S/(H²S+N) をかけ、観測の SNR が 1 未満の
     高周波を落とす（S は x̂0 の動径平均パワー、N は σ_tot²）
   val（tc_eval と同じ 160 枚）で比べ、RL-DC ありの設定のうち PSNR 最良・LPIPS 最良をテストする。

実行:
  python experiments/2026-10-09_rldc_improve.py --model unet_v2   （unet_v2 / tcnaf_indep / unet_orig）
  python experiments/2026-10-09_rldc_improve.py --report
出力: results/rldc_improve/<キー>.json、results/rldc_improve_2026-10-09.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.blur_estimate import predict_clipped  # noqa: E402
from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tc_eval", ROOT / "experiments/2026-10-08_tc_eval.py"
)
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

OUT_DIR = ROOT / "results/rldc_improve"
REPORT = ROOT / "results/rldc_improve_2026-10-09.md"
STEPS, TAU, RL_N, EPS = 5, 0.001, 10, 1e-6
MODEL_KEYS = ("unet_v2", "tcnaf_indep", "unet_orig")

# 名前 → (種類, α, パラメータ)
VARIANTS: dict[str, tuple[str, float, float]] = {
    "RL-DC なし": ("none", 0.0, 0.0),
    "従来 RL-DC（α=0.5, N=10）": ("const", 0.5, 0.0),
    "最後は外す（α=0.5）": ("skip_last", 0.5, 0.0),
    "不一致原理 c=1.0・α=1": ("discrepancy", 1.0, 1.0),
    "不一致原理 c=1.0・α=0.5": ("discrepancy", 0.5, 1.0),
    "不一致原理 c=1.2・α=1": ("discrepancy", 1.0, 1.2),
    "帯域制限・α=0.5": ("band", 0.5, 0.0),
    "帯域制限・α=1": ("band", 1.0, 0.0),
}
LAMS = ("1", "推定NW")


def setting_name(variant: str, lam: str) -> str:
    return f"{variant}・λ {lam}"


def residual_ratio(d: BlurringDiffusion, x: torch.Tensor, y: torch.Tensor, t: int, s_tot: float):
    """‖H x − y‖_rms / σ_tot（[-1,1] 尺度）。"""
    tt = torch.full((x.shape[0],), t, dtype=torch.long, device=x.device)
    r = d.blur(x.clamp(-1, 1), tt) - y
    return float(r.pow(2).mean().sqrt()) / s_tot


def rl_discrepancy(d, x0, y, t: int, s_tot: float, c: float) -> tuple[torch.Tensor, int]:
    """残差が c·σ_tot 以下になるまで RL 反復（最大 RL_N 回）。(RL の結果, 反復回数) を返す。"""
    tt = torch.full((x0.shape[0],), t, dtype=torch.long, device=x0.device)
    xk = torch.clamp((x0 + 1.0) / 2.0, min=EPS)
    y01 = torch.clamp((y + 1.0) / 2.0, min=EPS)
    thr = c * s_tot / 2.0  # [0,1] 尺度
    n = 0
    for n in range(RL_N + 1):
        bx = torch.clamp(d.blur(xk, tt), min=EPS)
        if float((bx - y01).pow(2).mean().sqrt()) <= thr or n == RL_N:
            break
        xk = xk * d.blur(y01 / bx, tt)
    return xk * 2.0 - 1.0, n


def band_limit(d, x0: torch.Tensor, delta: torch.Tensor, t: int, s_tot: float) -> torch.Tensor:
    """補正量 delta に Wiener 型の重み H²S/(H²S+N) をかける（周波数領域）。"""
    _, _, h, w = x0.shape
    fy = torch.fft.fftfreq(h, device=x0.device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=x0.device).view(1, -1)
    f = torch.sqrt(fx**2 + fy**2)
    sig = float(d.sigmas[t])
    H2 = torch.exp(-4.0 * math.pi**2 * sig**2 * f**2)  # |H|²
    # S: x̂0 の動径平均パワー（リングごと）
    X = torch.fft.fft2(x0 - x0.mean(dim=(-2, -1), keepdim=True))
    P = X.abs().pow(2)[0, 0]
    ring = torch.round(f * max(h, w)).long()
    nr = int(ring.max()) + 1
    s_ring = torch.zeros(nr, device=x0.device).scatter_add_(0, ring.flatten(), P.flatten())
    cnt = torch.zeros(nr, device=x0.device).scatter_add_(
        0, ring.flatten(), torch.ones_like(P).flatten()
    )
    S = (s_ring / cnt.clamp(min=1))[ring]
    N = s_tot**2 * h * w
    W = H2 * S / (H2 * S + N)
    return torch.fft.ifft2(torch.fft.fft2(delta) * W).real


@torch.no_grad()
def restore(model, d, y, t_hat: int, s_tot: float, carry, variant: str):
    """5 ステップの逆過程（deblur.diffusion.restore と同じ更新式）に、改良版の RL-DC を入れたもの。

    戻り値: (復元画像, 各ステップの RL の反復回数)
    """
    kind, alpha, p = VARIANTS[variant]
    steps = d.step_schedule(d.num_timesteps, STEPS, t_hat)
    x, iters = y, []
    for k, t_idx in enumerate(steps):
        last = k == len(steps) - 1
        t = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=x.device)
        x0 = model(x, t)
        s = torch.quantile(x0.abs().view(x0.shape[0], -1), 0.99, dim=1, keepdim=True)[0]
        s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
        x0 = torch.clamp(x0, -s, s) / s
        if kind in ("const", "skip_last") and not (kind == "skip_last" and last):
            x0 = d.apply_richardson_lucy(x0, y, RL_N, alpha, psf_t=t_hat)
            iters.append(RL_N)
        elif kind == "discrepancy":
            rl, n = rl_discrepancy(d, x0, y, t_hat, s_tot, p)
            x0 = (1.0 - alpha) * x0 + alpha * rl
            iters.append(n)
        elif kind == "band":
            rl = d.apply_richardson_lucy(x0, y, RL_N, 1.0, psf_t=t_hat)
            x0 = x0 + alpha * band_limit(d, x0, rl - x0, t_hat, s_tot)
            iters.append(RL_N)
        else:
            iters.append(0)
        if last:
            return x0, iters
        t_next = torch.full_like(t, steps[k + 1])
        x = d.blur(x0, t_next) + carry * (x - d.blur(x0, t))
    return x, iters


def evaluate(key: str, dev: str) -> dict:
    model, _, src = tc.load_model(key, dev)
    est_run = tc.find_run("estimator")
    est = build_model("estimator").to(dev).eval()
    est.load_state_dict(
        torch.load(est_run / "checkpoints/last.pt", map_location=dev, weights_only=True)
    )
    d = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)
    r = tc.Restorer(model, est, d)

    def prepare(y):
        info = r.prepare(y, None, need_e33=False)
        t_hat = info["t_推定NW"]
        n = info["n_推定NW"]
        s_tot = math.sqrt(float(n[0]) ** 2 + QUANTIZATION_STD**2)
        carries = {"1": 1.0, "推定NW": carry_from_noise(n, STEPS, TAU)}
        return t_hat, s_tot, carries

    # 1) val（診断と全設定）
    sc = tc.Scorer(dev)
    diag: dict[str, list[float]] = {}
    iters: dict[str, list[list[int]]] = {}
    for sname, paths, _ in tc.val_sets():
        for p in paths[: tc.VAL_PER_SET]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.VAL_GT / f"{p.stem}.jpg", (100, 100))
            gt_t = torch.from_numpy(gt).float().div(127.5).sub(1).view(1, 1, 100, 100).to(dev)
            t_hat, s_tot, carries = prepare(y)
            diag.setdefault("正解", []).append(residual_ratio(d, gt_t, y, t_hat, s_tot))
            x1 = predict_clipped(model, y, t_hat)
            diag.setdefault("1 回予測 x̂0", []).append(residual_ratio(d, x1, y, t_hat, s_tot))
            for lam in LAMS:
                for v in VARIANTS:
                    x, it = restore(model, d, y, t_hat, s_tot, carries[lam], v)
                    n = setting_name(v, lam)
                    sc.add((sname, n), gt, to_uint8(x[0]))
                    iters.setdefault(n, []).append(it)
                    if v in ("RL-DC なし", "従来 RL-DC（α=0.5, N=10）"):
                        diag.setdefault(f"5 ステップ {n}", []).append(
                            residual_ratio(d, x, y, t_hat, s_tot)
                        )
        print(f"[{key}] val {sname} 完了", flush=True)
    val = sc.means()
    names = [setting_name(v, lam) for lam in LAMS for v in VARIANTS]
    overall = {}
    for n in names:
        rows = [v for (_, nn), v in val.items() if nn == n]
        tot = sum(v[3] for v in rows)
        overall[n] = [sum(v[i] * v[3] for v in rows) / tot for i in range(3)]
    with_rl = [n for n in names if not n.startswith("RL-DC なし")]
    best_psnr = max(with_rl, key=lambda n: overall[n][0])
    best_lpips = min(with_rl, key=lambda n: overall[n][2])
    # テスト: RL-DC なし・従来（λ 両方）と、val で選んだ 2 設定
    test_names = sorted(
        {setting_name(v, lam) for lam in LAMS for v in list(VARIANTS)[:2]} | {best_psnr, best_lpips}
    )
    sc = tc.Scorer(dev)
    for tname, paths, _ in tc.test_sets():
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, s_tot, carries = prepare(y)
            for n in test_names:
                v, lam = n.rsplit("・λ ", 1)
                x, _ = restore(model, d, y, t_hat, s_tot, carries[lam], v)
                sc.add((tname, n), gt, to_uint8(x[0]))
        print(f"[{key}] test {tname} 完了", flush=True)
    return {
        "key": key,
        "name": tc.MODELS[key][0],
        "source": src,
        "estimator": est_run.name,
        "diag": {k: [float(np.mean(v)), float(np.median(v))] for k, v in diag.items()},
        "iters": {k: np.mean(np.array(v), axis=0).tolist() for k, v in iters.items()},
        "val": {f"{a}|{b}": v for (a, b), v in val.items()},
        "val_overall": overall,
        "best_psnr": best_psnr,
        "best_lpips": best_lpips,
        "test": {f"{a}|{b}": v for (a, b), v in sc.means().items()},
    }


def report() -> None:
    res = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("*.json"))
    }
    L = [
        "# RL-DC の改良（2026-10-09）",
        "",
        "スクリプト: `experiments/2026-10-09_rldc_improve.py`。5 ステップ、t̂ と雑音は推定NW（案 3）。"
        "PSNR / SSIM / LPIPS。",
        "",
    ]
    for key in [k for k in MODEL_KEYS if k in res]:
        r = res[key]
        L += [
            f"## {r['name']}（`{r['source']}`）",
            "",
            "### 診断: 残差 ‖H x − y‖_rms / σ_tot（val 160 枚）",
            "",
        ]
        L += ["| 画像 | 平均 | 中央値 |", "|---|---|---|"]
        L += [f"| {k} | {v[0]:.3f} | {v[1]:.3f} |" for k, v in r["diag"].items()]
        L += [
            "",
            "### val 全体（PSNR 順）",
            "",
            "| 設定 | PSNR | SSIM | LPIPS | RL 反復（各ステップの平均） |",
        ]
        L += ["|---|---|---|---|---|"]
        for n, v in sorted(r["val_overall"].items(), key=lambda kv: -kv[1][0]):
            it = ", ".join(f"{a:.1f}" for a in r["iters"][n])
            mark = " ★PSNR" if n == r["best_psnr"] else ""
            mark += " ★LPIPS" if n == r["best_lpips"] else ""
            L.append(f"| {n}{mark} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} | {it} |")
        L += [
            "",
            "### テスト",
            "",
            "| テスト | 設定 | PSNR | SSIM | LPIPS |",
            "|---|---|---|---|---|",
        ]
        for k, v in r["test"].items():
            t, n = k.split("|", 1)
            L.append(f"| {t} | {n} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} |")
        L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("✅", REPORT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_KEYS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="val 各 2 枚・テストなしで動作確認")
    args = ap.parse_args()
    if args.report:
        report()
        return
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    if args.smoke:
        tc.VAL_PER_SET = 2
        tc.test_sets = lambda: []
    res = evaluate(args.model, dev)
    out = OUT_DIR / (f"{args.model}_smoke.json" if args.smoke else f"{args.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("✅", out)


if __name__ == "__main__":
    main()
