"""学習し直した重みで、推論のハイパーパラメータを検証用データ（学習に使っていない 468 枚の一部）で選び直す（2026-10-18）。

背景（研究メモ §37）: これまでの重みは検証用を含む全 4,683 枚で学習していたので、検証用で選んだ値が学習で見た画像に
合わせたものになっていた。splits/train.txt の 4,215 枚で学習し直した重み（DEBLUR_TRAIN_SPLIT=1）で、
論文で「検証用で選んだ」と書いている値を、元と同じ基準で選び直す。

選ぶもの（元の基準）:
  1. τ_n（適応 λ の許容量）: 検証用 100 枚（splits/val_select.txt）× 雑音 0・0.02・0.05（σ=2.0）で、RL-DC なし・5 ステップの
     平均が「PSNR の低下が最良の候補から 0.1 dB 以内」のうち LPIPS が最小のもの（2 の α・s0 と同じ規則）。
     2 つの予測ネットワークの平均で 1 つ選ぶ。元の基準（平均 SSIM 最大）では候補の端の 0.0001 が選ばれ、SSIM は候補の範囲で
     ほぼ変わらなかった（0.888〜0.892）ので、ユーザーの判断で 2026-10-19 にこの規則に変えた（研究メモ §37）。
  2. RL-DC の α と閾値 s0: tc_eval の検証用 160 枚（σ=0.75〜2.0 と雑音 0・0.05、各 20 枚）で、λ は推定した雑音から（1 の τ_n）、
     「PSNR の低下が RL-DC なしから 0.1 dB 以内」のルールのうち LPIPS が最小のもの。予測ネットワークごとに選ぶ（研究メモ §23）。
確認するもの（選んだ値が新しい重みでも妥当か）:
  3. ステップ数 S（3・5・10）と RL-DC の反復回数 N（5・10・20）: 1・2 で選んだ値で、検証用 160 枚の PSNR・LPIPS と処理時間。
  4. 1 回の予測の観測との残差の比 ‖D(x̂0, t̂) − y‖ / 雑音の量（量子化を含む）の中央値（3 章の 0.97、研究メモ §22）。

実行（学習し直した重みで）:
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-10-18_reselect_hparams.py
  python experiments/2026-10-18_reselect_hparams.py --smoke   （各セット 2 枚、今の重みで動作確認）
  python experiments/2026-10-18_reselect_hparams.py --report
出力: results/reselect_hparams/result.json、results/reselect_hparams_2026-10-18.md
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import list_images, load_image, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rldc_improve", ROOT / "experiments/2026-10-09_rldc_improve.py"
)
ri = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ri)
tc = ri.tc

OUT = ROOT / "results/reselect_hparams/result.json"
REPORT = ROOT / "results/reselect_hparams_2026-10-18.md"
MODEL_KEYS = ("unet_v2", "tcnaf_indep")
TAUS = (0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008)
TAU_NOISES = ("0.0", "0.02", "0.05")
ALPHAS = (0.025, 0.05, 0.1, 0.15, 0.25, 0.5)
S0S = (0.0, 0.75, 1.0, 1.25, 1.5, 1.75)
PSNR_TOL = 0.1
STEPS_CHECK = (3, 5, 10)
N_CHECK = (5, 10, 20)
NONE = "RL-DC なし"

for _a in ALPHAS:
    ri.VARIANTS[f"最後は外す（α={_a}）"] = ("skip_last", _a, 0.0)


def skip_last(a: float) -> str:
    return f"最後は外す（α={a}）"


class Pipe:
    """予測ネットワーク 1 つと推定ネットワークで 1 枚を復元する。"""

    def __init__(self, key: str, dev: str) -> None:
        self.dev = dev
        self.model, _, self.src = tc.load_model(key, dev)
        self.est_run = tc.find_run("estimator")
        self.est = build_model("estimator").to(dev).eval()
        self.est.load_state_dict(
            torch.load(self.est_run / "checkpoints/last.pt", map_location=dev, weights_only=True)
        )
        self.d = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)

    @torch.no_grad()
    def estimate(self, y: torch.Tensor) -> tuple[int, torch.Tensor]:
        t_hat, n_hat = self.est.estimate(y, tc.T)
        return int(t_hat[0]), n_hat.view(-1)

    @torch.no_grad()
    def run(self, y, t_hat: int, n_hat, tau: float, variant: str, steps: int, rl_n: int):
        """ri.restore を S・N を変えて呼ぶ（ri のモジュール変数を一時的に書き換える）。"""
        s_tot = math.sqrt(float(n_hat[0]) ** 2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(n_hat, steps, tau)
        ri.STEPS, ri.RL_N = steps, rl_n
        try:
            x, _ = ri.restore(self.model, self.d, y, t_hat, s_tot, lam, variant)
        finally:
            ri.STEPS, ri.RL_N = 5, 10
        return to_uint8(x[0])


def score(sc, gt, img) -> list[float]:
    sc.acc.clear()
    sc.add("x", gt, img)
    return [sc.acc["x"][i][0] for i in range(3)]


def tau_sets(smoke: bool) -> list[tuple[str, list[Path]]]:
    """検証用 100 枚（splits/val_select.txt から作った derived/val_select_*）。"""
    out = []
    for n in TAU_NOISES:
        files = list_images(ROOT / f"derived/val_select_sigma2.0_noise{n}")
        out.append((f"雑音 {n}", files[: 2 if smoke else None]))
    return out


# ---------------------------------------------------------------- 1. τ_n
def eval_tau(p: Pipe, sc, smoke: bool) -> dict[str, list]:
    """τ ごとの画像ごとの [PSNR, SSIM, LPIPS]。"""
    rec: dict[str, list] = {str(t): [] for t in TAUS}
    for _, paths in tau_sets(smoke):
        for f in paths:
            y = load_image(f, 100).unsqueeze(0).to(p.dev)
            gt = load_gray(tc.VAL_GT / f"{f.stem}.jpg", (100, 100))
            t_hat, n_hat = p.estimate(y)
            for t in TAUS:
                rec[str(t)].append(score(sc, gt, p.run(y, t_hat, n_hat, t, NONE, 5, 10)))
    return rec


def select_tau(per_model: dict[str, dict]) -> tuple[float, list]:
    table = []
    for t in TAUS:
        allv = [v for m in per_model.values() for v in m[str(t)]]
        mean = np.mean(allv, axis=0).tolist()
        table.append((t, mean))
    top = max(m[0] for _, m in table)
    ok = [(t, m) for t, m in table if m[0] >= top - PSNR_TOL]
    best = min(ok, key=lambda tm: tm[1][2])[0]
    return best, table


# ---------------------------------------------------------------- 2. α・s0
def val_images(smoke: bool) -> list[tuple[str, Path]]:
    out = []
    for sname, paths, _ in tc.val_sets():
        for f in paths[: 2 if smoke else tc.VAL_PER_SET]:
            out.append((sname, f))
    return out


def eval_rldc(p: Pipe, sc, tau: float, smoke: bool) -> list[dict]:
    rows = []
    for sname, f in val_images(smoke):
        y = load_image(f, 100).unsqueeze(0).to(p.dev)
        gt = load_gray(tc.VAL_GT / f"{f.stem}.jpg", (100, 100))
        t_hat, n_hat = p.estimate(y)
        row = {"set": sname, "stem": f.stem, "sigma_hat": float(p.d.sigmas[t_hat]), "m": {}}
        for v in [NONE] + [skip_last(a) for a in ALPHAS]:
            row["m"][v] = score(sc, gt, p.run(y, t_hat, n_hat, tau, v, 5, 10))
        rows.append(row)
    return rows


def apply_rule(rows: list[dict], a: float, s0: float) -> list[float]:
    v = [r["m"][skip_last(a)] if r["sigma_hat"] >= s0 else r["m"][NONE] for r in rows]
    return np.mean(v, axis=0).tolist()


def select_rldc(rows: list[dict]) -> tuple[tuple[float, float], list]:
    base = np.mean([r["m"][NONE] for r in rows], axis=0).tolist()
    table = [((a, s0), apply_rule(rows, a, s0)) for a, s0 in itertools.product(ALPHAS, S0S)]
    ok = [(rule, m) for rule, m in table if m[0] >= base[0] - PSNR_TOL]
    best = min(ok, key=lambda rm: rm[1][2])[0] if ok else (0.0, math.inf)
    return best, [((0.0, math.inf), base)] + table


# ---------------------------------------------------------------- 3. S・N の確認、4. 残差の比
def eval_checks(p: Pipe, sc, tau: float, a: float, s0: float, smoke: bool) -> dict:
    res: dict = {"S": {}, "N": {}, "time_S": {}}
    imgs = val_images(smoke)
    for steps in STEPS_CHECK:
        vals, t0 = [], time.perf_counter()
        for _, f in imgs:
            y = load_image(f, 100).unsqueeze(0).to(p.dev)
            gt = load_gray(tc.VAL_GT / f"{f.stem}.jpg", (100, 100))
            t_hat, n_hat = p.estimate(y)
            v = skip_last(a) if float(p.d.sigmas[t_hat]) >= s0 else NONE
            vals.append(score(sc, gt, p.run(y, t_hat, n_hat, tau, v, steps, 10)))
        res["S"][str(steps)] = np.mean(vals, axis=0).tolist()
        res["time_S"][str(steps)] = (time.perf_counter() - t0) / len(imgs)
    for rl_n in N_CHECK:
        vals = []
        for _, f in imgs:
            y = load_image(f, 100).unsqueeze(0).to(p.dev)
            gt = load_gray(tc.VAL_GT / f"{f.stem}.jpg", (100, 100))
            t_hat, n_hat = p.estimate(y)
            v = skip_last(a) if float(p.d.sigmas[t_hat]) >= s0 else NONE
            vals.append(score(sc, gt, p.run(y, t_hat, n_hat, tau, v, 5, rl_n)))
        res["N"][str(rl_n)] = np.mean(vals, axis=0).tolist()
    # 残差の比（1 回の予測、動的クリッピングあり）
    ratios = []
    with torch.no_grad():
        for _, f in imgs:
            y = load_image(f, 100).unsqueeze(0).to(p.dev)
            t_hat, n_hat = p.estimate(y)
            t = torch.full((1,), t_hat, dtype=torch.long, device=p.dev)
            x0 = p.model(y, t)
            s = torch.clamp(torch.quantile(x0.abs().view(1, -1), 0.99), min=1.0)
            x0 = torch.clamp(x0, -s, s) / s
            r = float(torch.sqrt(torch.mean((p.d.blur(x0, t) - y) ** 2)))
            s_tot = math.sqrt(float(n_hat[0]) ** 2 + QUANTIZATION_STD**2)
            ratios.append(r / s_tot)
    res["residual_ratio_median"] = float(np.median(ratios))
    return res


def evaluate(dev: str, smoke: bool) -> dict:
    sc = tc.Scorer(dev)
    pipes = {k: Pipe(k, dev) for k in MODEL_KEYS}
    res: dict = {
        "train_split": tc.TRAIN_SPLIT,
        "estimator": pipes[MODEL_KEYS[0]].est_run.name,
        "models": {k: p.src for k, p in pipes.items()},
        "tau": {},
    }
    for k, p in pipes.items():
        res["tau"][k] = eval_tau(p, sc, smoke)
        print(f"[{k}] τ 完了", flush=True)
    tau, _ = select_tau(res["tau"])
    res["tau_selected"] = tau
    res["rldc_rows"], res["rldc_selected"], res["checks"] = {}, {}, {}
    for k, p in pipes.items():
        rows = eval_rldc(p, sc, tau, smoke)
        (a, s0), _ = select_rldc(rows)
        res["rldc_rows"][k], res["rldc_selected"][k] = rows, [a, s0]
        print(f"[{k}] α・s0 完了: α={a}, s0={s0}", flush=True)
        res["checks"][k] = eval_checks(p, sc, tau, a, s0, smoke)
        print(f"[{k}] 確認 完了", flush=True)
    return res


def fmt(m: list[float]) -> str:
    return f"{m[0]:.2f} / {m[1]:.4f} / {m[2]:.4f}"


def report(smoke: bool) -> None:
    r = json.loads(OUT.with_name(f"result{'_smoke' if smoke else ''}.json").read_text("utf-8"))
    tau, table = select_tau(r["tau"])
    L = [
        "# 推論のハイパーパラメータの選び直し（2026-10-18）",
        "",
        "スクリプト: `experiments/2026-10-18_reselect_hparams.py`。研究メモ §37。"
        f"重み: 推定 `{r['estimator']}`、"
        + "、".join(f"{k} `{v}`" for k, v in r["models"].items()),
        f"（学習し直した重み: {r['train_split']}）。指標は PSNR / SSIM / LPIPS（画像全体、検証用）。",
        "",
        f"## 1. τ_n（検証用 100 枚 × 雑音 {', '.join(TAU_NOISES)}、RL-DC なし、2 つの予測の平均。PSNR の低下が最良から {PSNR_TOL} dB 以内で LPIPS 最小）→ τ_n = {tau}",
        "",
        "| τ_n | PSNR / SSIM / LPIPS |",
        "|---|---|",
        *[f"| {t}{' ★' if t == tau else ''} | {fmt(m)} |" for t, m in table],
        "",
        f"## 2. RL-DC の α・s0（検証用 160 枚、PSNR の低下 {PSNR_TOL} dB 以内で LPIPS 最小）",
        "",
    ]
    for k in MODEL_KEYS:
        (a, s0), tab = select_rldc(r["rldc_rows"][k])
        L += [f"### {tc.MODELS[k][0]} → α = {a}、s0 = {s0}", ""]
        L += ["| α | " + " | ".join(f"s0={s}" for s in S0S) + " |", "|---|" + "---|" * len(S0S)]
        L.append(f"| RL-DC なし | {fmt(tab[0][1])} |" + " |" * (len(S0S) - 1))
        d = {rule: m for rule, m in tab[1:]}
        for al in ALPHAS:
            cells = [
                ("**" + fmt(d[(al, s)]) + "**") if (al, s) == (a, s0) else fmt(d[(al, s)])
                for s in S0S
            ]
            L.append(f"| {al} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## 3. ステップ数 S と RL-DC の反復回数 N の確認（検証用 160 枚、選んだ τ_n・α・s0）", ""]
    L += [
        "| 予測 | "
        + " | ".join(f"S={s}" for s in STEPS_CHECK)
        + " | "
        + " | ".join(f"N={n}" for n in N_CHECK)
        + " | 残差の比の中央値 |",
        "|---|" + "---|" * (len(STEPS_CHECK) + len(N_CHECK) + 1),
    ]
    for k in MODEL_KEYS:
        c = r["checks"][k]
        cells = [f"{fmt(c['S'][str(s)])}（{c['time_S'][str(s)]:.3f} s）" for s in STEPS_CHECK]
        cells += [fmt(c["N"][str(n)]) for n in N_CHECK]
        L.append(
            f"| {tc.MODELS[k][0]} | " + " | ".join(cells) + f" | {c['residual_ratio_median']:.2f} |"
        )
    L.append("")
    out = REPORT.with_name(REPORT.stem + "_smoke.md") if smoke else REPORT
    out.write_text("\n".join(L), encoding="utf-8")
    print("✅", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        set_seed(42, True)
        torch.cuda.set_per_process_memory_fraction(0.3)
        res = evaluate("cuda", a.smoke)
        out = OUT.with_name("result_smoke.json") if a.smoke else OUT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("✅", out)
    report(a.smoke)


if __name__ == "__main__":
    main()
