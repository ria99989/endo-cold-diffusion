"""ジャーナルの表 2（主な比較）・表 3（アブレーション）・図 4（ボケの強さ）の数値を、同じ条件でまとめて出す（2026-10-17）。

背景: 表の数値の出典が複数のスクリプト（tc_eval、rldc_adaptive、cond_ddpm、thesis_ch6）に分かれていて、処理時間の測り方や
評価した画像の集合が少しずつ違う。論文の表は、全ての手法を同じ画像・同じ評価（tc_eval の Scorer）・同じ GPU で出し直す。

テスト（experiments/2026-10-08_tc_eval.py の test_sets と同じ画像）:
  EDD2020 386 枚（σ=2.0・雑音 0.02）、雑音 0.05 の 97 枚（σ=2.0）、ボケ σ=0.75〜2.0 の各 40 枚（雑音 0.02）、
  学習にないボケ 6 種の各 40 枚。
方法:
  ボケ入力、古典的な RL 法（真の PSF、20 回。反復回数は thesis_ch6 で val から選んだもの）、NAFNet・Restormer（直接回帰）、
  条件付き DDPM 5・50 ステップ（シード 0）、
  予測ネットワーク 2 つについてアブレーション:
    1step       予測を 1 回だけ（t̂ は推定ネットワーク）
    mismatch    時刻の対応の誤り: T=5 のスケジュールの時刻 0〜4 をそのままネットワークに与える（従来の推論、研究メモ §4）、λ=1
    cold        時刻の対応を保った 5 ステップ、λ=1（元の Cold Diffusion の更新式）
    cold_lam    ＋適応 λ
    rl_orig     ＋従来の RL-DC（全ての画像・全てのステップ、α=0.5）、λ=1（ICPE 版の RL-DC）
    rl_always   ＋RL-DC を全ての画像に（α=0.1、最後のステップは外す、適応 λ）
    （キーなし）最終版: ＋ボケの強さに応じた RL-DC（σ̂_b ≥ s0）
    oracle      最終版で、t̂・σ̂_n の代わりに真値を与える（ボケと雑音が既知のセットのみ）
評価: 端の BORDER 画素を除いた中央で PSNR・SSIM・LPIPS（主、2026-10-18 から。研究メモ §35: 旧 386 枚は replicate、
  手法の D は reflect で端の処理が違い、全体の PSNR が端の処理の一致・不一致に左右される）。全体の値も metrics_full に残す。
処理時間: EDD2020 の先頭 50 枚で、1 枚ずつ（推定を含む）、GPU の同期を取って測る（最初の 5 枚は除く）。

実行:
  python experiments/2026-10-17_journal_tables.py            （約 50 分）
  python experiments/2026-10-17_journal_tables.py --smoke    （各セット 2 枚）
  python experiments/2026-10-17_journal_tables.py --report
  python experiments/2026-10-17_journal_tables.py --nopad   （パディングなしの集合、ESM 2。§41）
出力: results/journal_tables/result.json、results/journal_tables_2026-10-17.md、
      paper/journal/tables/{main_comparison,ablation,blur_strength}{,_full}.csv（_full は画像全体、ESM 2）、
      figures/journal/blur_strength.xlsx → blur_strength_{psnr,lpips}.{pdf,png,tif}（Excel）
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hallucination_compare", ROOT / "experiments/2026-10-17_hallucination_compare.py"
)
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)
tc, nf, cd, ri = hc.tc, hc.nf, hc.cd, hc.ri

OUT = ROOT / "results/journal_tables/result.json"
REPORT = ROOT / "results/journal_tables_2026-10-17.md"
TABLES = ROOT / "paper/journal/tables"
BORDER = 8  # 評価で除く端の画素数（研究メモ §35）
RL_ITERS = 20  # 古典 RL 法の反復回数（results/thesis_ch6_classic_rl.md で val から選んだ）
PRED = {"unet_v2": "改良 TransUNet", "tcnaf_indep": "時刻条件付き NAFNet"}
PRED_EN = {"unet_v2": "TransUNet", "tcnaf_indep": "NAFNet"}
ABL = {
    "1step": ("予測を 1 回だけ", "Single prediction"),
    "mismatch": (
        "5 ステップ・時刻の対応の誤り（T=5 の時刻）・λ=1",
        "5 steps, mismatched time indices, λ = 1",
    ),
    "cold": ("5 ステップ・λ=1（元の Cold Diffusion）", "5 steps, λ = 1"),
    "cold_lam": ("＋適応 λ", "+ adaptive λ"),
    "rl_orig": (
        "＋従来の RL-DC（全画像・全ステップ α=0.5、λ=1）",
        "+ RL-DC at all steps (α = 0.5, λ = 1)",
    ),
    "rl_always": ("＋RL-DC を全画像に（最後は外す）", "+ RL-DC on all images"),
    "final": ("＋ボケの強さに応じた RL-DC（提案）", "+ blur-adaptive RL-DC (proposed)"),
    "oracle": ("提案で t̂・σ̂_n を真値に", "Proposed with true blur and noise"),
}
BASE = {
    "input": ("ボケ入力", "Blurry input"),
    "rl_true": ("古典的な RL 法（真の PSF）", "RL deconvolution (true PSF)"),
    "nafnet": ("NAFNet（直接回帰）", "NAFNet (direct)"),
    "restormer": ("Restormer（直接回帰）", "Restormer (direct)"),
    "ddpm5": ("条件付き DDPM 5 ステップ", "Cond. DDPM (5 steps)"),
    "ddpm50": ("条件付き DDPM 50 ステップ", "Cond. DDPM (50 steps)"),
}
SIGMAS = ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0")
TIMED = ("rl_true", "nafnet", "restormer", "ddpm5", "ddpm50", "unet_v2", "tcnaf_indep")


def methods() -> dict[str, tuple[str, str]]:
    m = dict(BASE)
    for k in PRED:
        for a, (ja, en) in ABL.items():
            key = k if a == "final" else f"{k}_{a}"
            m[key] = (f"{PRED[k]}: {ja}", f"{PRED_EN[k]}: {en}")
    return m


NOPAD = (
    ROOT / "derived/nopad"
)  # 端のパディングなしの集合（experiments/2026-10-22_nopad_tests.py、研究メモ §41）


def nopad_sets() -> list[tuple[str, list[Path], float | None, float | None]]:
    """test_sets() と同じ名前・画像・条件で、パディングなしの劣化画像にしたもの（正解は NOPAD/gt）。"""
    out = []
    for name, paths, sig, noise in test_sets():
        if name == hc.MAIN:
            folder = "main_sigma2.0_noise0.02"
        elif name.startswith("雑音 0.05"):
            folder = "noise0.05"
        elif name.startswith("ボケ σ="):
            folder = "sigma" + name.split("=")[1]
        else:
            folder = "unseen_" + name.split()[-1]
        out.append((name, [NOPAD / folder / f"{p.stem}.png" for p in paths], sig, noise))
    return out


def test_sets() -> list[tuple[str, list[Path], float | None, float | None]]:
    """（名前、画像、真のボケ σ、真の雑音）"""
    sets: list = [
        (hc.MAIN, hc.test_sets()[0][1], 2.0, 0.02)
    ]  # 2026-10-18 から reflect の集合（§36）
    files = read_file_list(ROOT / "derived/edd_sigma2.0_noise0.05", ROOT / "splits/edd_sweep.txt")
    sets.append(("雑音 0.05（97 枚）", files, 2.0, 0.05))
    for name, paths, sig in tc.test_sets():
        if name.startswith("ボケ σ="):
            sets.append((name, paths, sig, 0.02))
        elif name.startswith("学習にないボケ"):
            sets.append((name, paths, None, None))
    return sets


class Runner:
    def __init__(self, dev: str) -> None:
        self.r = hc.Restorers(dev)
        self.dev = dev
        self.d5 = BlurringDiffusion(0.02, 2.0, 5, device=dev)

    def sigma_to_t(self, sigma: float) -> int:
        return int(torch.argmin((self.r.d.sigmas - sigma).abs()))

    @staticmethod
    def clip(x0: torch.Tensor) -> torch.Tensor:
        s = torch.quantile(x0.abs().view(x0.shape[0], -1), 0.99, dim=1, keepdim=True)[0]
        s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
        return torch.clamp(x0, -s, s) / s

    def rl_true(self, y: torch.Tensor, sigma: float) -> torch.Tensor:
        """古典的な RL 法（観測から始め、真の σ のガウシアンを PSF に RL_ITERS 回）。"""
        return self.r.d.apply_richardson_lucy(y, y, RL_ITERS, 1.0, psf_t=self.sigma_to_t(sigma))

    def mismatch(self, model, y: torch.Tensor, t_hat: int) -> torch.Tensor:
        """従来の推論: T=5 のスケジュールの時刻 k をそのままネットワークに与え、T=5 のボケで更新（λ=1）。"""
        k0 = round(t_hat / (tc.T - 1) * 4)
        x = y
        for k in range(k0, -1, -1):
            t = torch.full((1,), k, dtype=torch.long, device=self.dev)
            x0 = self.clip(model(x, t))
            if k == 0:
                return x0
            x = x - self.d5.blur(x0, t) + self.d5.blur(x0, t - 1)
        return x

    def final(self, key: str, y, t_hat: int, n: float, rule: str = "adaptive"):
        model = self.r.models[key][0]
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(torch.tensor([n], device=self.dev), ri.STEPS, ri.TAU)
        on = rule == "always" or float(self.r.d.sigmas[t_hat]) >= nf.S0[key]
        variant = f"最後は外す（α={nf.ALPHAS[key]}）" if on else "RL-DC なし"
        return ri.restore(model, self.r.d, y, t_hat, s_tot, lam, variant)[0]

    @torch.no_grad()
    def run(self, y: torch.Tensor, sigma: float | None, noise: float | None) -> dict:
        r, out = self.r, {}
        out["input"] = y
        if sigma is not None:
            out["rl_true"] = self.rl_true(y, sigma)
        for k in ("nafnet", "restormer"):
            out[k] = r.models[k][0](y)
        for s in (5, 50):
            out[f"ddpm{s}"] = r.dd.sample(r.ddpm, y, s, cd.gen(0))
        t_hat, n_hat = r.est.estimate(y, tc.T)
        t_hat, n = int(t_hat[0]), float(n_hat[0])
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
        for k in PRED:
            model = r.models[k][0]
            t = torch.full((1,), t_hat, dtype=torch.long, device=self.dev)
            out[f"{k}_1step"] = self.clip(model(y, t))
            out[f"{k}_mismatch"] = self.mismatch(model, y, t_hat)
            out[f"{k}_cold"] = ri.restore(model, r.d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
            out[f"{k}_cold_lam"] = ri.restore(model, r.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
            out[f"{k}_rl_orig"] = ri.restore(
                model, r.d, y, t_hat, s_tot, 1.0, "従来 RL-DC（α=0.5, N=10）"
            )[0]
            out[f"{k}_rl_always"] = self.final(k, y, t_hat, n, "always")
            out[k] = self.final(k, y, t_hat, n)
            if sigma is not None and noise is not None:
                out[f"{k}_oracle"] = self.final(k, y, self.sigma_to_t(sigma), noise)
        return {k: to_uint8(v[0]) for k, v in out.items()}

    def timing(self, paths: list[Path], n: int = 50, warm: int = 5) -> dict[str, float]:
        """方法ごとの 1 枚の時間 [s]（推定を含む）。"""
        r = self.r
        fns = {
            "rl_true": lambda y: self.rl_true(y, 2.0),
            "nafnet": lambda y: r.models["nafnet"][0](y),
            "restormer": lambda y: r.models["restormer"][0](y),
            "ddpm5": lambda y: r.dd.sample(r.ddpm, y, 5, cd.gen(0)),
            "ddpm50": lambda y: r.dd.sample(r.ddpm, y, 50, cd.gen(0)),
            "unet_v2": lambda y: r.final("unet_v2", y),
            "tcnaf_indep": lambda y: r.final("tcnaf_indep", y),
        }
        res = {}
        with torch.no_grad():
            for k, fn in fns.items():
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


def evaluate(dev: str, smoke: bool, only_main: bool = False, nopad: bool = False) -> dict:
    """only_main: 主なテスト集合だけを計算し、他の集合は既存の result.json の値を残す。
    nopad: パディングなしの集合（nopad_sets()）で評価する。処理時間は測らない（ESM 2 用、2026-10-22）。
    """
    run = Runner(dev)
    sc, sc_full = tc.Scorer(dev), tc.Scorer(dev)
    res: dict = {"meta": run.r.meta, "n": {}, "border": BORDER}
    if only_main:
        old = json.loads(OUT.read_text(encoding="utf-8"))
        res["n"] = {s: v for s, v in old["n"].items() if s != hc.MAIN}
    c = slice(BORDER, -BORDER)
    for sname, paths, sigma, noise in nopad_sets() if nopad else test_sets():
        if only_main and sname != hc.MAIN:
            continue
        paths = paths[: 2 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = (
                load_gray(NOPAD / "gt" / f"{p.stem}.png")
                if nopad
                else load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            )
            for k, img in run.run(y, sigma, noise).items():
                sc.add((sname, k), gt[c, c], img[c, c])
                sc_full.add((sname, k), gt, img)
        res["n"][sname] = len(paths)
        print(f"  {sname} 完了（{len(paths)} 枚）", flush=True)
    res["metrics"] = {f"{s}|{k}": v for (s, k), v in sc.means().items()}
    res["metrics_full"] = {f"{s}|{k}": v for (s, k), v in sc_full.means().items()}
    if only_main:
        for key in ("metrics", "metrics_full"):
            keep = {k: v for k, v in old[key].items() if not k.startswith(hc.MAIN + "|")}
            res[key] = {**keep, **res[key]}
    if nopad:
        res["time"] = {}
        return res
    res["time"] = run.timing(test_sets()[0][1], n=3 if smoke else 50, warm=1 if smoke else 5)
    return res


# ---------------------------------------------------------------- 表・図
def report(smoke: bool, full: bool = False) -> None:
    """full=True のときは、パディングなしの集合（result_nopad.json、§41）の画像全体の値（metrics_full）で
    *_full.csv と *_full.md を出す（ESM 2 用、2026-10-20、2026-10-22 にパディングなしの集合へ変更）。
    処理時間は本文と同じ result.json の値を使う。
    """
    rsfx = "_smoke" if smoke else ""
    r = json.loads(OUT.with_name(f"result{rsfx}.json").read_text(encoding="utf-8"))
    if full:
        t = r["time"]
        r = json.loads(OUT.with_name(f"result_nopad{rsfx}.json").read_text(encoding="utf-8"))
        r["time"] = t
    sfx = rsfx + ("_full" if full else "")
    met, ms = r["metrics_full" if full else "metrics"], methods()
    hal_path = ROOT / "results/hallucination_ablation/result.json"
    hal = json.loads(hal_path.read_text(encoding="utf-8"))["sets"] if hal_path.exists() else {}

    def m(s: str, k: str) -> list[float] | None:
        return met.get(f"{s}|{k}")

    L = [
        "# ジャーナルの表 2・3・図 4 の数値（2026-10-17）",
        "",
        "スクリプト: `experiments/2026-10-17_journal_tables.py`。全ての方法を同じ画像・同じ評価（tc_eval の Scorer: PSNR・SSIM・LPIPS）で出した。"
        + (
            "評価はパディングなしの集合（derived/nopad、研究メモ §41）の画像全体（ESM 2 用。本文の表は中央）。"
            if full
            else f"評価は端の {r.get('border', 0)} 画素を除いた中央（研究メモ §35）。"
        )
        + "処理時間は EDD2020 の先頭 50 枚、1 枚ずつ（推定を含む）、RTX 4060 Ti。",
        "",
        f"重み: 条件付き DDPM `{r['meta']['ddpm']}`、推定ネットワーク `{r['meta']['estimator']}`、"
        + "、".join(f"{k} `{v}`" for k, v in r["meta"]["models"].items()),
        "",
    ]
    # 表 2
    edd = "EDD2020 386 枚"
    main_keys = [
        "input",
        "rl_true",
        "nafnet",
        "restormer",
        "ddpm5",
        "ddpm50",
        "unet_v2",
        "tcnaf_indep",
    ]
    L += [
        "## 表 2: 主な比較（EDD2020 386 枚）",
        "",
        "| 方法 | PSNR | SSIM | LPIPS | 時間 [s] |",
        "|---|---|---|---|---|",
    ]
    rows2 = []
    for k in main_keys:
        v = m(edd, k)
        t = r["time"].get(k)
        name = ms[k][0] if k not in PRED else f"提案（{PRED[k]}）"
        en = ms[k][1] if k not in PRED else f"Proposed ({PRED_EN[k]})"
        L.append(
            f"| {name} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} | {'' if t is None else f'{t:.3f}'} |"
        )
        rows2.append(
            {
                "method": en,
                "psnr": f"{v[0]:.2f}",
                "ssim": f"{v[1]:.4f}",
                "lpips": f"{v[2]:.4f}",
                "time_s": "" if t is None else f"{t:.3f}",
            }
        )
    L.append("")
    # 表 3
    abl_sets = [edd, "ボケ σ=0.75", "雑音 0.05（97 枚）"]
    L += [
        "## 表 3: アブレーション（PSNR / LPIPS。足した成分は §33 の EDD2020 386 枚の値）",
        "",
        "| 予測ネットワーク | 設定 | " + " | ".join(abl_sets) + " | 足した成分（EDD2020） |",
        "|---|---|" + "---|" * (len(abl_sets) + 1),
    ]
    rows3 = []
    hal_key = {"1step": "_1step", "cold": "_cold", "cold_lam": "_cold_lam", "final": ""}
    for k in PRED:
        for a, (ja, en) in ABL.items():
            key = k if a == "final" else f"{k}_{a}"
            cells, rec = [], {"predictor": PRED_EN[k], "setting": en}
            for s in abl_sets:
                v = m(s, key)
                cells.append("—" if v is None else f"{v[0]:.2f} / {v[2]:.4f}")
                tag = s.split("（")[0].replace(" ", "_")
                rec[f"{tag}_psnr"] = "" if v is None else f"{v[0]:.2f}"
                rec[f"{tag}_lpips"] = "" if v is None else f"{v[2]:.4f}"
            added = ""
            if a in hal_key and edd in hal:
                added = f"{hal[edd]['mean'][k + hal_key[a]]['added']:.3f}"
            rec["added_edd"] = added
            L.append(f"| {PRED[k]} | {ja} | " + " | ".join(cells) + f" | {added or '—'} |")
            rows3.append(rec)
    L.append("")
    # 図 4 とボケの表
    blur_sets = [f"ボケ σ={s}" for s in SIGMAS] + [
        s for s in r["n"] if s.startswith("学習にないボケ")
    ]
    fig_keys = ["input", "rl_true", "nafnet", "restormer", "ddpm50", "unet_v2", "tcnaf_indep"]
    L += [
        "## 図 4: ボケの強さ・学習にないボケ（PSNR / LPIPS、各 40 枚、雑音 0.02）",
        "",
        "| テスト | "
        + " | ".join(ms[k][0] if k not in PRED else f"提案（{PRED[k]}）" for k in fig_keys)
        + " |",
        "|---|" + "---|" * len(fig_keys),
    ]
    rows4 = []
    for s in blur_sets:
        cells, rec = (
            [],
            {"test": s.replace("ボケ σ=", "sigma=").replace("学習にないボケ ", "unseen ")},
        )
        for k in fig_keys:
            v = m(s, k)
            cells.append("—" if v is None else f"{v[0]:.2f} / {v[2]:.4f}")
            rec[f"{k}_psnr"] = "" if v is None else f"{v[0]:.2f}"
            rec[f"{k}_lpips"] = "" if v is None else f"{v[2]:.4f}"
        L.append(f"| {s} | " + " | ".join(cells) + " |")
        rows4.append(rec)
    L.append("")
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text("\n".join(L), encoding="utf-8")
    print("✅", REPORT.with_name(REPORT.stem + sfx + ".md"))
    for name, rows in (("main_comparison", rows2), ("ablation", rows3), ("blur_strength", rows4)):
        p = TABLES / f"{name}{sfx}.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("✅", p)
    if not full:
        blur_chart(r, sfx)


def blur_chart(r: dict, sfx: str) -> None:
    """ボケの強さと PSNR・LPIPS（Excel の散布図、§30 の noise_comparison と同じ体裁）。"""
    from deblur.excel_chart import METHOD_LOOK, ChartBook, Series

    # 色・線種・マーカーは図 3（雑音）と共通（deblur.excel_chart.METHOD_LOOK、2026-10-23）
    keys = [
        ("nafnet", "NAFNet (direct)"),
        ("restormer", "Restormer (direct)"),
        ("ddpm50", "Cond. DDPM (50 steps)"),
        ("rl_true", "RL (true PSF)"),
        ("unet_v2", "Proposed (TransUNet)"),
        ("tcnaf_indep", "Proposed (NAFNet)"),
    ]
    header = ["sigma"] + [f"{k}_{m}" for k, *_ in keys for m in ("psnr", "lpips")]
    rows = []
    for s in SIGMAS:
        row: list = [float(s)]
        for k, *_ in keys:
            v = r["metrics"][f"ボケ σ={s}|{k}"]
            row += [v[0], v[2]]
        rows.append(row)
    book = ChartBook(ROOT / f"figures/journal/blur_strength{sfx}.xlsx", style="journal")
    book.add_data("data", header, rows)
    for j, (metric, title, fmt, yr) in enumerate(
        (
            ("psnr", "PSNR (dB)", "0", (30, 42, 2)),
            ("lpips", "LPIPS", "0.00", (0, 0.35, 0.05)),
        )
    ):
        book.line_chart(
            metric,
            "data",
            x_col=0,
            series=[
                Series(name, 1 + 2 * i + j, *METHOD_LOOK[name]) for i, (_, name) in enumerate(keys)
            ],
            x_title="Blur strength σ (pixels)",
            y_title=title,
            # 凡例は a・b の下に 1 つだけ横に並べる（legend シート、2026-11-07）
            height_mm=72,
            x_range=(0.5, 2.25, 0.25),
            y_range=yr,
            x_fmt="0.00",
            y_fmt=fmt,
            legend=None,
            plot_layout={"x": 0.17, "y": 0.05, "width": 0.79, "height": 0.72},
        )
    book.legend_chart(
        "legend",
        "data",
        [Series(name, 1 + 2 * i, *METHOD_LOOK[name]) for i, (_, name) in enumerate(keys)],
        width_mm=170,
        height_mm=12,
    )
    book.close()
    for f in book.export():
        print("✅", f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only-main", action="store_true", help="主なテスト集合だけ計算し直す")
    ap.add_argument(
        "--nopad", action="store_true", help="パディングなしの集合で評価（result_nopad.json）"
    )
    a = ap.parse_args()
    if not a.report:
        set_seed(42, True)
        torch.cuda.set_per_process_memory_fraction(0.3)
        res = evaluate("cuda", a.smoke, a.only_main, a.nopad)
        out = OUT.with_name(
            f"result{'_nopad' if a.nopad else ''}{'_smoke' if a.smoke else ''}.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("✅", out)
    report(a.smoke)
    if OUT.with_name(f"result_nopad{'_smoke' if a.smoke else ''}.json").exists():
        report(a.smoke, full=True)


if __name__ == "__main__":
    main()
