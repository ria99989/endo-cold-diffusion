"""適応的な要素ごとの寄与（査読者 1 の 1・査読者 3 の M8・査読者 2 の A1、2026-11-27）。

目的: 性能の向上が元の Cold Diffusion のサンプリングだけでなく、追加した適応的な要素
（ボケの強さに応じた開始時刻・ノイズに応じた λ・ボケの強さに応じた RL-DC）によることを、画像ごとに劣化が違う条件で示す。

テスト集合（新規、査読者 2 の A1 の提案どおり）: EDD2020 の 386 枚の各画像に、σ ∼ U(0.5, 2.0)、σn ∼ U(0, 0.05) の劣化
（ガウシアンボケ、カーネル 101・reflect → ガウスノイズ → クランプ → 8 bit。deblur.degrade と同じ手順）。乱数はファイル名から決める
（seed + crc32）。劣化画像は derived/edd_random_s0.5-2.0_n0-0.05/、値は同じフォルダの params.csv。
段階（予測ネットワーク 2 つそれぞれ、5 ステップ）:
  A  元の Cold Diffusion: 固定の開始時刻 t = 49（σ=2.0）、λ=1、データ整合なし（適応的な要素なし）
  B  ＋ボケの強さに応じた開始時刻（推定した t̂ から始める）
  C  ＋ノイズに応じた λ（推定した σ̂_n から）
  D  ＋RL-DC を全ての画像に（α・最後のステップを外すのは提案と同じ）
  E  ＋ボケの強さに応じた RL-DC（σ̂_b ≥ s0 の画像だけ）= 提案手法
  O  E で t̂・σ̂_n を真値に（理想条件）
  参考: 直接回帰の NAFNet・Restormer、ボケ入力
統計: 段階の差（B−A、C−B、E−C、E−D）ごとに、画像ごとの対応のある Wilcoxon 符号順位検定（両側）、改善した画像の割合、
  ブートストラップ（10,000 回、画像の再標本）の 95 % 信頼区間。区分（σ: 0.5–1.0・1.0–1.5・1.5–2.0、σn: 0–0.0167・0.0167–0.0333・0.0333–0.05）ごとの平均の差も出す。
評価: 表 2・3 と同じ中央 84×84 の PSNR・SSIM・LPIPS。学習し直した重み（DEBLUR_TRAIN_SPLIT=1）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-27_adaptive_components.py [--smoke] [--report]
出力: results/adaptive_components/{per_image.json,summary.json}、results/adaptive_components_2026-11-27.md
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import list_images, load_image, to_uint8  # noqa: E402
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

SET_DIR = ROOT / "derived/edd_random_s0.5-2.0_n0-0.05"
SEED = 20261127
OUT = ROOT / "results/adaptive_components"
REPORT = ROOT / "results/adaptive_components_2026-11-27.md"
STAGES = {
    "A": "元の Cold Diffusion（固定の開始 t=49、λ=1、DC なし）",
    "B": "＋ボケの強さに応じた開始時刻（t̂）",
    "C": "＋ノイズに応じた λ",
    "D": "＋RL-DC を全ての画像に",
    "E": "＋ボケの強さに応じた RL-DC（提案手法）",
    "O": "提案手法で t̂・σ̂_n を真値に（理想条件）",
}
DIFFS = [
    ("B", "A", "ボケの強さに応じた開始時刻"),
    ("C", "B", "ノイズに応じた λ"),
    ("E", "C", "ボケの強さに応じた RL-DC"),
    ("E", "D", "RL-DC を使う画像を選ぶこと"),
    ("E", "A", "適応的な要素の全体"),
]
S_BINS = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0001)]
N_BINS = [(0.0, 0.05 / 3), (0.05 / 3, 0.1 / 3), (0.1 / 3, 0.05001)]


def make_set() -> list[dict]:
    """劣化画像と params.csv を作る（既にあれば読むだけ）。"""
    pfile = SET_DIR / "params.csv"
    if pfile.exists():
        with open(pfile, encoding="utf-8") as f:
            return [
                {"stem": r["stem"], "sigma": float(r["sigma"]), "noise": float(r["noise"])}
                for r in csv.DictReader(f)
            ]
    SET_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in list_images(ROOT / "data/EDD2020/originalImages"):
        g = torch.Generator().manual_seed(SEED + zlib.crc32(p.name.encode()))
        sigma = float(0.5 + 1.5 * torch.rand(1, generator=g))
        noise = float(0.05 * torch.rand(1, generator=g))
        d = BlurringDiffusion(sigma, sigma, 1)
        x = load_image(p, 100).unsqueeze(0)
        y = d.blur(x, torch.zeros(1, dtype=torch.long))
        y = y + torch.randn(y.shape, generator=g) * noise
        Image.fromarray(to_uint8(y[0]), mode="L").save(SET_DIR / f"{p.stem}.png", format="PNG")
        rows.append({"stem": p.stem, "sigma": sigma, "noise": noise})
    with open(pfile, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "sigma", "noise"])
        w.writeheader()
        w.writerows(rows)
    (SET_DIR / "README.txt").write_text(
        f"EDD2020 386 枚、σ∼U(0.5,2.0)、σn∼U(0,0.05)（[-1,1] 尺度）、seed={SEED}+crc32(ファイル名)。"
        "experiments/2026-11-27_adaptive_components.py で作成。\n",
        encoding="utf-8",
    )
    return rows


@torch.no_grad()
def evaluate(smoke: bool) -> list[dict]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    params = make_set()[: 3 if smoke else None]
    run = jt.Runner(dev)
    r = run.r
    sc = tc.Scorer(dev)
    c = slice(jt.BORDER, -jt.BORDER)
    out = []
    for i, pr in enumerate(params):
        y = load_image(SET_DIR / f"{pr['stem']}.png", 100).unsqueeze(0).to(dev)
        gt = load_gray(tc.EDD_GT / f"{pr['stem']}.jpg", (100, 100))
        t_hat, n_hat = r.est.estimate(y, tc.T)
        t_hat, n = int(t_hat[0]), float(n_hat[0])
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
        t_true = run.sigma_to_t(pr["sigma"])
        imgs = {
            "input": y,
            "nafnet": r.models["nafnet"][0](y),
            "restormer": r.models["restormer"][0](y),
        }
        for k in jt.PRED:
            model = r.models[k][0]
            alpha_v = f"最後は外す（α={nf.ALPHAS[k]}）"
            imgs[f"{k}|A"] = ri.restore(model, r.d, y, tc.T - 1, s_tot, 1.0, "RL-DC なし")[0]
            imgs[f"{k}|B"] = ri.restore(model, r.d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
            imgs[f"{k}|C"] = ri.restore(model, r.d, y, t_hat, s_tot, lam, "RL-DC なし")[0]
            imgs[f"{k}|D"] = ri.restore(model, r.d, y, t_hat, s_tot, lam, alpha_v)[0]
            imgs[f"{k}|E"] = run.final(k, y, t_hat, n)
            imgs[f"{k}|O"] = run.final(k, y, t_true, pr["noise"])
        m = {}
        for key, v in imgs.items():
            sc.acc.clear()
            sc.add("x", gt[c, c], to_uint8(v[0])[c, c])
            m[key] = [sc.acc["x"][j][0] for j in range(3)]
        out.append(
            {
                **pr,
                "t_hat": t_hat,
                "t_true": t_true,
                "noise_hat": n,
                "rl_on": {k: float(r.d.sigmas[t_hat]) >= nf.S0[k] for k in jt.PRED},
                "m": m,
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} 枚", flush=True)
    return out


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict]) -> dict:
    s: dict = {"n": len(rows), "means": {}, "diffs": {}, "bins": {}}
    keys = list(rows[0]["m"])
    for k in keys:
        s["means"][k] = np.mean([r["m"][k] for r in rows], axis=0).tolist()
    for k in jt.PRED:
        for a, b, name in DIFFS:
            for mi, mname in ((0, "psnr"), (2, "lpips")):
                d = np.array([r["m"][f"{k}|{a}"][mi] - r["m"][f"{k}|{b}"][mi] for r in rows])
                better = (d > 0) if mname == "psnr" else (d < 0)
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(d) > 5 else float("nan")
                s["diffs"][f"{k}|{a}-{b}|{mname}"] = {
                    "name": name,
                    "mean": float(d.mean()),
                    "ci": boot_ci(d),
                    "frac_better": float(better.mean()),
                    "p": p,
                }
        # 区分ごとの平均の差（LPIPS と PSNR）
        for si, (s0, s1) in enumerate(S_BINS):
            for ni, (n0, n1) in enumerate(N_BINS):
                rr = [r for r in rows if s0 <= r["sigma"] < s1 and n0 <= r["noise"] < n1]
                if not rr:
                    continue
                cell = {"n": len(rr)}
                for a, b, _ in DIFFS:
                    for mi, mname in ((0, "psnr"), (2, "lpips")):
                        cell[f"{a}-{b}|{mname}"] = float(
                            np.mean([r["m"][f"{k}|{a}"][mi] - r["m"][f"{k}|{b}"][mi] for r in rr])
                        )
                cell["rl_on_frac"] = float(np.mean([r["rl_on"][k] for r in rr]))
                s["bins"][f"{k}|{si}|{ni}"] = cell
    t_err = np.array([r["t_hat"] - r["t_true"] for r in rows])
    s["estimator"] = {
        "t_mae": float(np.abs(t_err).mean()),
        "t_bias": float(t_err.mean()),
        "noise_mae": float(np.mean([abs(r["noise_hat"] - r["noise"]) for r in rows])),
    }
    return s


def report(s: dict) -> str:
    L = [
        "# 適応的な要素ごとの寄与（画像ごとに劣化が違うテスト集合、2026-11-27）\n",
        f"EDD2020 の {s['n']} 枚、各画像に σ∼U(0.5, 2.0)、σn∼U(0, 0.05)。PSNR [dB] / SSIM / LPIPS（中央 84×84）。",
        f"推定器: t̂ の平均絶対誤差 {s['estimator']['t_mae']:.2f} 区間（偏り {s['estimator']['t_bias']:+.2f}）、"
        f"σ̂_n の平均絶対誤差 {s['estimator']['noise_mae']:.4f}。\n",
        "## 段階ごとの平均\n",
        "| 段階 | " + " | ".join(jt.PRED.values()) + " |",
        "|---|---|---|",
    ]
    for st, name in STAGES.items():
        L.append(
            f"| {st}: {name} | "
            + " | ".join(
                "{:.2f} / {:.4f} / {:.4f}".format(*s["means"][f"{k}|{st}"]) for k in jt.PRED
            )
            + " |"
        )
    for k, name in (
        ("input", "ボケ入力"),
        ("nafnet", "NAFNet（直接回帰）"),
        ("restormer", "Restormer（直接回帰）"),
    ):
        v = s["means"][k]
        L.append(f"| 参考: {name} | {v[0]:.2f} / {v[1]:.4f} / {v[2]:.4f} | 同左 |")
    L.append("\n## 要素ごとの差（後の段階 − 前の段階）\n")
    L.append(
        "平均の差 [95 % 信頼区間]、改善した画像の割合、Wilcoxon の p 値。PSNR は正、LPIPS は負が改善。\n"
    )
    for k, kname in jt.PRED.items():
        L.append(f"### {kname}\n")
        L.append("| 要素 | PSNR の差 | 改善 | p | LPIPS の差 | 改善 | p |")
        L.append("|---|---|---|---|---|---|---|")
        for a, b, name in DIFFS:
            ps, lp = s["diffs"][f"{k}|{a}-{b}|psnr"], s["diffs"][f"{k}|{a}-{b}|lpips"]
            L.append(
                f"| {name}（{a}−{b}） | {ps['mean']:+.3f} [{ps['ci'][0]:+.3f}, {ps['ci'][1]:+.3f}] | {ps['frac_better'] * 100:.0f} % | {ps['p']:.1e} "
                f"| {lp['mean']:+.4f} [{lp['ci'][0]:+.4f}, {lp['ci'][1]:+.4f}] | {lp['frac_better'] * 100:.0f} % | {lp['p']:.1e} |"
            )
        L.append("")
    L.append("## 劣化の区分ごとの LPIPS の差（後 − 前、負が改善）\n")
    for k, kname in jt.PRED.items():
        L.append(f"### {kname}\n")
        L.append(
            "| σ の区分 | σn の区分 | 枚数 | 開始時刻（B−A） | λ（C−B） | RL-DC（E−C） | RL-DC を使った割合 |"
        )
        L.append("|---|---|---|---|---|---|---|")
        for si, (s0, s1) in enumerate(S_BINS):
            for ni, (n0, n1) in enumerate(N_BINS):
                cell = s["bins"].get(f"{k}|{si}|{ni}")
                if cell:
                    L.append(
                        f"| {s0:.1f}–{min(s1, 2.0):.1f} | {n0:.3f}–{min(n1, 0.05):.3f} | {cell['n']} | "
                        f"{cell['B-A|lpips']:+.4f} | {cell['C-B|lpips']:+.4f} | {cell['E-C|lpips']:+.4f} | {cell['rl_on_frac'] * 100:.0f} % |"
                    )
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    per = OUT / ("per_image_smoke.json" if a.smoke else "per_image.json")
    if not a.report:
        rows = evaluate(a.smoke)
        per.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(per.read_text(encoding="utf-8"))
    s = summarize(rows)
    (OUT / ("summary_smoke.json" if a.smoke else "summary.json")).write_text(
        json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    md = report(s)
    if not a.smoke:
        REPORT.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
