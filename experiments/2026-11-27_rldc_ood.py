"""RL-DC が想定外のノイズ・ボケに対して性能を下支えするか（2026-11-27、ユーザーの依頼）。

仮説: 予測ネットワークは学習の分布（ガウシアンボケ σ ≤ 2.0、ガウスノイズ σn ≤ 0.05）の外では誤った予測をしうるが、
RL-DC は観測 y との整合を取り直すので、外れた予測を観測の側に引き戻し、性能の落ち込み（特に悪い画像）を抑える。

想定外の条件（EDD2020、GT は data/EDD2020/originalImages）:
  ノイズ（ボケは σ=2.0 のガウシアン、97 枚 = splits/edd_sweep.txt）
    gauss0.07・gauss0.1   学習の範囲を超えるガウスノイズ（既存の derived/edd_sigma2.0_noise{0.07,0.1}）
    poisson1000・poisson300   ポアソンノイズ（[0,1] の明るさ × ピークの光子数を平均とする。300 は範囲の外の強さ）
    mixed                 ポアソン（ピーク 1000）＋ガウス 0.02（実際のセンサーに近い混合）
  ボケ（ノイズはガウス 0.02）
    disk2・disk3           円盤状の焦点ずれボケ（半径 2・3 画素、97 枚）
    gauss2.5・gauss3.0     学習の最大を超えるガウシアン（既存の derived/edd_sigma{2.5,3.0}_noise0.02、97 枚）
    aniso2.0_0.75・aniso1.5_1.0・motion5・motion9・motion13   既存の学習にないボケ（derived/blur_mismatch、各 40 枚）
  参考: 学習の範囲の条件 in_range（σ=2.0・ガウス 0.02、97 枚）
比べる方法（予測ネットワーク 2 つ。t̂・σ̂_n・λ は推定ネットワークから、RL-DC の有無だけが違う）:
  C  RL-DC なし（適応 λ）
  D  RL-DC を全ての画像に（α・最後のステップを外すのは提案と同じ、PSF は推定したガウシアン）
  E  提案手法（σ̂_b ≥ s0 の画像だけ RL-DC）
  参考: ボケ入力、Restormer（直接回帰）
「下支え」の指標: 平均に加え、PSNR の下位 10 % の画像の平均、LPIPS の上位（悪い方）10 % の平均、入力より PSNR が下がった画像の割合。
  D−C・E−C の画像ごとの差に Wilcoxon 符号順位検定。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-27_rldc_ood.py [--smoke] [--report]
出力: derived/ood/<条件>/（新しく作る劣化画像）、results/rldc_ood/{per_image.json,summary.json}、results/rldc_ood_2026-11-27.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon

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
tc, ri, nf = jt.tc, jt.ri, jt.nf

OOD = ROOT / "derived/ood"
SWEEP = ROOT / "splits/edd_sweep.txt"
OUT = ROOT / "results/rldc_ood"
REPORT = ROOT / "results/rldc_ood_2026-11-27.md"
NOISE_CONDS = ("in_range", "gauss0.07", "gauss0.1", "poisson1000", "poisson300", "mixed")
BLUR_CONDS = (
    "disk2",
    "disk3",
    "gauss2.5",
    "gauss3.0",
    "aniso2.0_0.75",
    "aniso1.5_1.0",
    "motion5",
    "motion9",
    "motion13",
)
METHODS = {"C": "RL-DC なし", "D": "RL-DC を全ての画像に", "E": "提案手法（適応的な RL-DC）"}


def disk_kernel(r: float, ss: int = 8) -> np.ndarray:
    """半径 r 画素の円盤（画素の中を ss×ss に分けて面積を数え、縁をなめらかにする）。"""
    n = int(math.ceil(r)) + 1
    ax = (np.arange(-n * ss, (n + 1) * ss) + 0.5) / ss - 0.5
    xx, yy = np.meshgrid(ax, ax)
    inside = (xx**2 + yy**2 <= r**2).astype(np.float64)
    k = inside.reshape(2 * n + 1, ss, 2 * n + 1, ss).mean(axis=(1, 3))
    return k / k.sum()


def gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    d = BlurringDiffusion(sigma, sigma, 1)
    return d.blur(x, torch.zeros(1, dtype=torch.long))


def make_cond(cond: str) -> list[Path]:
    """条件の劣化画像の一覧（無ければ作る）。"""
    existing = {
        "in_range": ROOT / "derived/edd_sigma2.0_noise0.02",
        "gauss0.07": ROOT / "derived/edd_sigma2.0_noise0.07",
        "gauss0.1": ROOT / "derived/edd_sigma2.0_noise0.1",
        "gauss2.5": ROOT / "derived/edd_sigma2.5_noise0.02",
        "gauss3.0": ROOT / "derived/edd_sigma3.0_noise0.02",
    }
    if cond in existing:
        return read_file_list(existing[cond], SWEEP)
    if cond in ("aniso2.0_0.75", "aniso1.5_1.0", "motion5", "motion9", "motion13"):
        return sorted((ROOT / "derived/blur_mismatch" / cond).glob("*.png"))
    out = OOD / cond
    stems = [
        Path(s.strip()).stem
        for s in SWEEP.read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]
    if not (out / "README.txt").exists():
        out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            x = load_image(ROOT / f"data/EDD2020/originalImages/{stem}.jpg", 100).unsqueeze(0)
            g = torch.Generator().manual_seed(zlib.crc32(f"ood/{cond}/{stem}".encode()))
            if cond.startswith("disk"):
                k = torch.from_numpy(disk_kernel(float(cond[4:]))).float()[None, None]
                p = k.shape[-1] // 2
                y = F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k)
                y = y + torch.randn(y.shape, generator=g) * 0.02
            else:
                b01 = ((gauss_blur(x, 2.0) + 1) / 2).clamp(0, 1)
                peak = 1000.0 if cond in ("poisson1000", "mixed") else 300.0
                y01 = torch.poisson(b01 * peak, generator=g) / peak
                y = y01 * 2 - 1
                if cond == "mixed":
                    y = y + torch.randn(y.shape, generator=g) * 0.02
            Image.fromarray(to_uint8(y[0]), mode="L").save(out / f"{stem}.png", format="PNG")
        (out / "README.txt").write_text(
            f"条件 {cond}、EDD2020 の 97 枚（splits/edd_sweep.txt）。experiments/2026-11-27_rldc_ood.py で作成。\n",
            encoding="utf-8",
        )
    return [out / f"{s}.png" for s in stems]


@torch.no_grad()
def evaluate(smoke: bool) -> list[dict]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = jt.Runner(dev)
    r = run.r
    sc = tc.Scorer(dev)
    c = slice(jt.BORDER, -jt.BORDER)
    rows = []
    for cond in (*NOISE_CONDS, *BLUR_CONDS):
        paths = make_cond(cond)[: 2 if smoke else None]
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            imgs = {"input": y, "restormer": r.models["restormer"][0](y)}
            for k in jt.PRED:
                model = r.models[k][0]
                imgs[f"{k}|C"] = ri.restore(model, r.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
                imgs[f"{k}|D"] = ri.restore(
                    model, r.d, y, t_hat, s_tot, lam, f"最後は外す（α={nf.ALPHAS[k]}）"
                )[0]
                imgs[f"{k}|E"] = run.final(k, y, t_hat, n)
            m = {}
            for key, v in imgs.items():
                sc.acc.clear()
                sc.add("x", gt[c, c], to_uint8(v[0])[c, c])
                m[key] = [sc.acc["x"][j][0] for j in range(3)]
            rows.append(
                {
                    "cond": cond,
                    "stem": p.stem,
                    "sigma_hat": float(r.d.sigmas[t_hat]),
                    "noise_hat": n,
                    "rl_on": {k: float(r.d.sigmas[t_hat]) >= nf.S0[k] for k in jt.PRED},
                    "m": m,
                }
            )
        print(f"  {cond} 完了（{len(paths)} 枚）", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    s: dict = {}
    for cond in dict.fromkeys(r["cond"] for r in rows):
        rr = [r for r in rows if r["cond"] == cond]
        inp = np.array([r["m"]["input"][0] for r in rr])
        cs: dict = {
            "n": len(rr),
            "sigma_hat": float(np.mean([r["sigma_hat"] for r in rr])),
            "noise_hat": float(np.mean([r["noise_hat"] for r in rr])),
        }
        for key in ("input", "restormer", *[f"{k}|{mm}" for k in jt.PRED for mm in METHODS]):
            v = np.array([r["m"][key] for r in rr])
            q = max(1, len(v) // 10)
            cs[key] = {
                "mean": v.mean(axis=0).tolist(),
                "psnr_low10": float(np.sort(v[:, 0])[:q].mean()),
                "lpips_high10": float(np.sort(v[:, 2])[-q:].mean()),
                "below_input": float(np.mean(v[:, 0] < inp)),
            }
        for k in jt.PRED:
            cs[f"{k}|rl_on"] = float(np.mean([r["rl_on"][k] for r in rr]))
            for a in ("D", "E"):
                for mi, mn in ((0, "psnr"), (2, "lpips")):
                    d = np.array([r["m"][f"{k}|{a}"][mi] - r["m"][f"{k}|C"][mi] for r in rr])
                    better = d > 0 if mn == "psnr" else d < 0
                    p = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(d) > 5 else float("nan")
                    cs[f"{k}|{a}-C|{mn}"] = {
                        "mean": float(d.mean()),
                        "frac_better": float(better.mean()),
                        "p": p,
                    }
        s[cond] = cs
    return s


def report(s: dict) -> str:
    L = [
        "# RL-DC は想定外のノイズ・ボケで性能を下支えするか（2026-11-27）\n",
        "PSNR [dB] / LPIPS（中央 84×84）。「下位 10 %」は PSNR が低い方の 10 % の画像の平均、「悪い 10 %」は LPIPS が高い方の 10 %、"
        "「入力未満」は入力より PSNR が下がった画像の割合。差は RL-DC なし（C）からの差（PSNR は正、LPIPS は負が改善）、p は Wilcoxon。\n",
    ]
    for k, kname in jt.PRED.items():
        L.append(f"## {kname}\n")
        L.append(
            "| 条件 | 枚数 | σ̂ の平均 | RL-DC を使った割合 | RL-DC なし（平均 / 下位 10 % / 悪い 10 % / 入力未満） | 全画像に RL-DC | 提案手法 | 全画像に RL-DC − なし（PSNR, LPIPS） | 提案 − なし（PSNR, LPIPS） |"
        )
        L.append("|---" * 9 + "|")
        for cond, cs in s.items():

            def cell(key):
                x = cs[key]
                return f"{x['mean'][0]:.2f} / {x['mean'][2]:.3f} ・ {x['psnr_low10']:.2f} / {x['lpips_high10']:.3f} ・ {x['below_input'] * 100:.0f} %"

            def diff(a):
                ps, lp = cs[f"{k}|{a}-C|psnr"], cs[f"{k}|{a}-C|lpips"]
                return (
                    f"{ps['mean']:+.2f} ({ps['frac_better'] * 100:.0f} %, p={ps['p']:.0e}), "
                    f"{lp['mean']:+.4f} ({lp['frac_better'] * 100:.0f} %, p={lp['p']:.0e})"
                )

            L.append(
                f"| {cond} | {cs['n']} | {cs['sigma_hat']:.2f} | {cs[f'{k}|rl_on'] * 100:.0f} % | {cell(f'{k}|C')} | "
                f"{cell(f'{k}|D')} | {cell(f'{k}|E')} | {diff('D')} | {diff('E')} |"
            )
        L.append("")
    L.append("## 参考: ボケ入力と Restormer（直接回帰）\n")
    L.append("| 条件 | ボケ入力 | Restormer |")
    L.append("|---|---|---|")
    for cond, cs in s.items():
        L.append(
            f"| {cond} | {cs['input']['mean'][0]:.2f} / {cs['input']['mean'][2]:.3f} | "
            f"{cs['restormer']['mean'][0]:.2f} / {cs['restormer']['mean'][2]:.3f}（入力未満 {cs['restormer']['below_input'] * 100:.0f} %） |"
        )
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    per = OUT / ("per_image_smoke.json" if a.smoke else "per_image.json")
    if not a.report:
        per.write_text(json.dumps(evaluate(a.smoke), ensure_ascii=False), encoding="utf-8")
    s = summarize(json.loads(per.read_text(encoding="utf-8")))
    (OUT / ("summary_smoke.json" if a.smoke else "summary.json")).write_text(
        json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    md = report(s)
    if not a.smoke:
        REPORT.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
