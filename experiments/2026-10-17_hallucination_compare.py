"""手法の間での「正解と無関係な細部（ハルシネーション）」の比較（2026-10-17）。

背景: §21・§23（experiments/2026-10-10_rldc_fidelity.py）では、提案手法の中（RL-DC のあり・なし、USM）でだけ
周波数ごとの忠実性を比べた。ジャーナルで「雑音から画像を作る拡散モデルより、ありもしない構造を作りにくい」と
書けるかを確かめるため、同じ指標で直接回帰・条件付き DDPM・提案手法（最終版）を比べる。

指標（§23 と同じ定義。復元 r と正解 g のスペクトルのリングごとの積算、正解のパワーに対する比）:
  FRC = Σ Re(F_r F_g*) / √(Σ|F_r|² Σ|F_g|²)、パワー比 PR = Σ|F_r|² / Σ|F_g|²
  相関する成分 = PR·FRC²（正解に沿った細部）、無関係な成分 = PR·(1 − FRC²)（正解と無関係な描き足し・雑音）
  帯域: 中（0.10〜0.25 周期/画素、周期 4〜10 px）、高（0.25〜0.50、周期 2〜4 px = 幅 1〜2 画素の構造）
加えて、条件付き DDPM では乱数のシードを変えた 2 枚の差 (x₀ − x₁)/√2 のパワー（正解のパワーに対する比）を
帯域ごとに測る。これは観測で決まらず乱数で決まる成分で、決定的な手法（直接回帰・提案手法）では 0。

テスト: EDD2020 386 枚（σ=2.0・雑音 0.02）と、雑音 0・0.05・0.1 の 97 枚（splits/edd_sweep.txt、σ=2.0）。
方法: NAFNet・Restormer（直接回帰）、条件付き DDPM（DDIM 5・50 ステップ、シード 0）、
      提案手法の最終版（改良 TransUNet・時刻条件付き NAFNet。experiments/2026-10-16_noise_final.py と同じ手順）。

実行:
  python experiments/2026-10-17_hallucination_compare.py           （約 50 分）
  python experiments/2026-10-17_hallucination_compare.py --smoke   （各セット 3 枚）
  python experiments/2026-10-17_hallucination_compare.py --report
出力: results/hallucination/result.json、results/hallucination_2026-10-17.md、
      paper/journal/tables/hallucination.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.data import list_images, load_image, read_file_list, to_uint8  # noqa: E402
from deblur.ddpm import ConditionalDDPM  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402
from deblur.seed import set_seed  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nf = _load("noise_final", "2026-10-16_noise_final.py")
cd = _load("cond_ddpm_eval", "2026-10-16_cond_ddpm_eval.py")
fa = _load("frequency_analysis", "2026-10-09_frequency_analysis.py")
ri, tc = nf.ri, nf.tc

OUT = ROOT / "results/hallucination/result.json"
REPORT = ROOT / "results/hallucination_2026-10-17.md"
CSV_OUT = ROOT / "paper/journal/tables/hallucination.csv"
BANDS = {"mid": (0.10, 0.25), "high": (0.25, 0.50)}
BAND_NAMES = {"mid": "中（周期 4〜10 px）", "high": "高（周期 2〜4 px）"}
RING_F = np.arange(fa.N_RING) / fa.N
DDPM_STEPS = (5, 50)
METHODS = {
    "nafnet": "NAFNet（直接回帰）",
    "restormer": "Restormer（直接回帰）",
    "ddpm5": "条件付き DDPM 5 ステップ",
    "ddpm50": "条件付き DDPM 50 ステップ",
    "unet_v2": "提案（改良 TransUNet）",
    "tcnaf_indep": "提案（時刻条件付き NAFNet）",
}
EN = {
    "nafnet": "NAFNet (direct)",
    "restormer": "Restormer (direct)",
    "ddpm5": "Cond. DDPM (5 steps)",
    "ddpm50": "Cond. DDPM (50 steps)",
    "unet_v2": "Proposed (TransUNet)",
    "tcnaf_indep": "Proposed (NAFNet)",
}


# 主なテスト集合（EDD2020 386 枚、σ=2.0・雑音 0.02）。2026-10-18 から D と同じ reflect で作った derived の集合（研究メモ §36）。
# それまでは旧 blur_make_ab.py（replicate パディング）の data/synthetic_blurry_dataset/sigma_2.0_EDD_noisy
EDD_MAIN = ROOT / "derived/edd_sigma2.0_noise0.02"
MAIN = "EDD2020 386 枚"


def test_sets() -> list[tuple[str, list[Path]]]:
    sets = [(MAIN, list_images(EDD_MAIN))]
    for n in ("0.0", "0.05", "0.1"):
        files = read_file_list(
            ROOT / f"derived/edd_sigma2.0_noise{n}", ROOT / "splits/edd_sweep.txt"
        )
        sets.append((f"雑音 {n}（97 枚）", files))
    return sets


def to_float(img) -> np.ndarray:
    return np.asarray(img, dtype=np.float64) / 127.5 - 1.0


class Restorers:
    """各方法で 1 枚を復元する（出力は uint8 の PIL 画像）。"""

    def __init__(self, dev: str) -> None:
        self.dev = dev
        self.d = BlurringDiffusion(0.02, 2.0, tc.T, device=dev)
        est_run = tc.find_run("estimator")
        self.est = build_model("estimator").to(dev).eval()
        self.est.load_state_dict(
            torch.load(est_run / "checkpoints/last.pt", map_location=dev, weights_only=True)
        )
        self.models = {k: tc.load_model(k, dev) for k in ("nafnet", "restormer", *nf.S0)}
        run = cd.find_run()
        cfg = load_config(run / "config.yaml")
        self.ddpm = (
            build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
        )
        self.ddpm.load_state_dict(
            torch.load(run / "checkpoints/ema_last.pt", map_location=dev, weights_only=True)
        )
        dc = cfg.diffusion
        self.dd = ConditionalDDPM(dc.ddpm_timesteps, dc.ddpm_beta_start, dc.ddpm_beta_end, dev)
        self.meta = {
            "estimator": est_run.name,
            "ddpm": run.name,
            "models": {k: v[2] for k, v in self.models.items()},
        }

    @torch.no_grad()
    def final(self, key: str, y: torch.Tensor):
        """提案手法の最終版（noise_final と同じ: 推定ネットワーク＋適応 λ＋適応的な RL-DC）。"""
        t_hat, n_hat = self.est.estimate(y, tc.T)
        t_hat = int(t_hat[0])
        s_tot = math.sqrt(float(n_hat[0]) ** 2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
        variant = (
            f"最後は外す（α={nf.ALPHAS[key]}）"
            if float(self.d.sigmas[t_hat]) >= nf.S0[key]
            else "RL-DC なし"
        )
        x, _ = ri.restore(self.models[key][0], self.d, y, t_hat, s_tot, lam, variant)
        return to_uint8(x[0])

    @torch.no_grad()
    def run(self, y: torch.Tensor) -> tuple[dict, dict]:
        """{方法: 復元画像}、{DDPM のステップ数: シード 1 の画像}"""
        out = {k: to_uint8(self.models[k][0](y)[0]) for k in ("nafnet", "restormer")}
        alt = {}
        for s in DDPM_STEPS:
            out[f"ddpm{s}"] = to_uint8(self.dd.sample(self.ddpm, y, s, cd.gen(0))[0])
            alt[s] = to_uint8(self.dd.sample(self.ddpm, y, s, cd.gen(1))[0])
        for k in nf.S0:
            out[k] = self.final(k, y)
        return out, alt


def evaluate(dev: str, smoke: bool) -> dict:
    r = Restorers(dev)
    sc = tc.Scorer(dev)
    res: dict = {"meta": r.meta, "sets": {}}
    for sname, paths in test_sets():
        acc = {k: fa.Acc() for k in METHODS}
        seed_pow = {s: np.zeros(fa.N_RING) for s in DDPM_STEPS}
        for p in paths[: 3 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            fg = fa.spectrum(to_float(gt))
            out, alt = r.run(y)
            for k, img in out.items():
                sc.add((sname, k), gt, img)
                acc[k].add(fa.spectrum(to_float(img)), fg)
            for s, img1 in alt.items():
                diff = (to_float(out[f"ddpm{s}"]) - to_float(img1)) / math.sqrt(2)
                seed_pow[s] += fa.ring_sum(np.abs(np.fft.fft2(diff * fa.WIN)) ** 2)
        pg = next(iter(acc.values())).pg
        res["sets"][sname] = {
            "freq": {
                k: {"cross": a.cross.tolist(), "pr": a.pr.tolist(), "pg": a.pg.tolist()}
                for k, a in acc.items()
            },
            "seed": {str(s): (v / (pg + 1e-30)).tolist() for s, v in seed_pow.items()},
        }
        print(f"  {sname} 完了", flush=True)
    res["metrics"] = {f"{s}|{k}": v for (s, k), v in sc.means().items()}
    return res


def band_mean(a: np.ndarray, band: str) -> float:
    lo, hi = BANDS[band]
    m = (RING_F >= lo) & (RING_F <= hi)
    return float(a[m].mean())


def band_stats(f: dict, band: str) -> tuple[float, float, float, float]:
    """FRC、パワー比、相関する成分、無関係な成分（§23 と同じ）。"""
    cross, pr, pg = (np.array(f[k]) for k in ("cross", "pr", "pg"))
    frc = cross / np.sqrt(pr * pg + 1e-30)
    ratio = pr / (pg + 1e-30)
    return (
        band_mean(frc, band),
        band_mean(ratio, band),
        band_mean(ratio * frc**2, band),
        band_mean(ratio * (1 - frc**2), band),
    )


def report() -> None:
    r = json.loads(OUT.read_text(encoding="utf-8"))
    L = [
        "# 手法の間での正解と無関係な細部（ハルシネーション）の比較（2026-10-17）",
        "",
        "スクリプト: `experiments/2026-10-17_hallucination_compare.py`。"
        "指標は §23 と同じ（正解のパワーに対する比、リング平均）: 相関する成分 = PR·FRC²、"
        "**無関係な成分 = PR·(1 − FRC²)**（正解と無関係な描き足し・雑音）。"
        "DDPM の「シードで変わる成分」は、シード 0 と 1 の差 /√2 のパワー（観測で決まらない成分。決定的な手法では 0）。",
        "",
        f"重み: 条件付き DDPM `{r['meta']['ddpm']}`（EMA）、推定ネットワーク `{r['meta']['estimator']}`、"
        + "、".join(f"{k} `{v}`" for k, v in r["meta"]["models"].items()),
        "",
    ]
    rows_csv = []
    for sname, s in r["sets"].items():
        L += [f"## {sname}", ""]
        L += [
            "| 方法 | PSNR | LPIPS | "
            + " | ".join(
                f"{BAND_NAMES[b]} {c}"
                for b in BANDS
                for c in ("FRC", "相関する成分", "無関係な成分", "シードで変わる成分")
            )
            + " |"
        ]
        L += ["|---|---|---|" + "---|" * (4 * len(BANDS))]
        for k, name in METHODS.items():
            met = r["metrics"][f"{sname}|{k}"]
            cells = [f"{met[0]:.2f}", f"{met[2]:.4f}"]
            rec = {
                "test": sname,
                "method": EN[k],
                "psnr": f"{met[0]:.2f}",
                "lpips": f"{met[2]:.4f}",
            }
            for b in BANDS:
                frc, _, corr, unc = band_stats(s["freq"][k], b)
                seed = band_mean(np.array(s["seed"][k[4:]]), b) if k.startswith("ddpm") else 0.0
                cells += [f"{frc:.3f}", f"{corr:.3f}", f"{unc:.3f}", f"{seed:.3f}"]
                rec |= {
                    f"{b}_frc": f"{frc:.3f}",
                    f"{b}_correlated": f"{corr:.3f}",
                    f"{b}_uncorrelated": f"{unc:.3f}",
                    f"{b}_seed_dependent": f"{seed:.3f}",
                }
            L.append(f"| {name} | " + " | ".join(cells) + " |")
            rows_csv.append(rec)
        L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("✅", REPORT)
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    print("✅", CSV_OUT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    res = evaluate(dev, a.smoke)
    out = OUT.with_name("result_smoke.json") if a.smoke else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("✅", out)


if __name__ == "__main__":
    main()
