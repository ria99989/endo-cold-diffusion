"""古典的な理想条件の比較手法（真の PSF）を強くする（査読者 3 の M9、2026-12-01、研究メモ §92）。

今の比較手法: 観測から始め、真の σ のガウシアンを PSF に RL 法を 20 回（正則化なし。ぼかしは reflect の境界処理つき）。
加えるもの（どれも真の σ と、ウィーナーでは真の雑音の量を与える理想条件）:
  RL      反復回数 N ∈ {5, 10, 20, 50, 100}
  RL-TV   Dey et al. (2006) の全変動の正則化つき RL: x ← x · Hᵀ(y / Hx) / (1 − λ_TV · div(∇x / |∇x|_ε))、
          λ_TV ∈ {0.002, 0.005, 0.01, 0.02} × N ∈ {20, 50, 100}
  Wiener  ウィーナーフィルタ（鏡像で 2 倍に広げて FFT、S/N の比は正解のパワースペクトルの平均と真の雑音から。
          正解の平均スペクトルは学習用ではなく検証用の正解から作る）
設定は検証用の 160 枚（tc.val_sets()、真の σ が分かる）で「PSNR が最良から 0.1 dB 以内で LPIPS 最小」（提案手法と同じ規則）で
方法ごとに選び、テスト集合（表 2a の主な集合・雑音 0.05・ボケ σ = 0.75〜2.0）で 1 回だけ評価する。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_rl_baseline.py [--smoke]
出力: results/rl_baseline/result{,_smoke}.json、results/rl_baseline_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
_spec = importlib.util.spec_from_file_location(
    "jt", ROOT / "experiments/2026-10-17_journal_tables.py"
)
jt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jt)
tc = jt.tc

OUT = ROOT / "results/rl_baseline"
REPORT = ROOT / "results/rl_baseline_2026-12-01.md"
PSNR_TOL = 0.1
EPS = 1e-6
N = 100


def rl(d, y: torch.Tensor, t: int, iters: int, lam_tv: float = 0.0) -> torch.Tensor:
    tt = torch.full((1,), t, dtype=torch.long, device=y.device)
    yy = torch.clamp((y + 1) / 2, min=EPS)
    x = yy.clone()
    for _ in range(iters):
        ratio = d.blur(yy / torch.clamp(d.blur(x, tt), min=EPS), tt)
        if lam_tv > 0:
            gx = torch.diff(x, dim=-1, append=x[..., -1:])
            gy = torch.diff(x, dim=-2, append=x[..., -1:, :])
            nrm = torch.sqrt(gx**2 + gy**2 + 1e-4)
            nx, ny = gx / nrm, gy / nrm
            div = (nx - torch.roll(nx, 1, -1)) + (ny - torch.roll(ny, 1, -2))
            x = x * ratio / torch.clamp(1 - lam_tv * div, min=0.1)
        else:
            x = x * ratio
        x = torch.clamp(x, min=EPS)
    return x * 2 - 1


def mean_spectrum(gts: list[np.ndarray]) -> np.ndarray:
    s = np.zeros((2 * N, 2 * N))
    for g in gts:
        e = np.block([[g, g[:, ::-1]], [g[::-1], g[::-1, ::-1]]])
        s += np.abs(np.fft.fft2(e - e.mean())) ** 2
    return s / len(gts)


def wiener(y: torch.Tensor, sigma: float, noise: float, spec: np.ndarray) -> torch.Tensor:
    g = y[0, 0].cpu().numpy().astype(np.float64)
    e = np.block([[g, g[:, ::-1]], [g[::-1], g[::-1, ::-1]]])
    f = np.fft.fftfreq(2 * N)
    fx, fy = np.meshgrid(f, f)
    h = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    npow = (noise**2 + QUANTIZATION_STD**2) * (2 * N) ** 2
    m = e.mean()
    x = np.real(np.fft.ifft2(np.fft.fft2(e - m) * h / (h**2 + npow / np.maximum(spec, 1e-12)))) + m
    return torch.from_numpy(x[:N, :N]).float()[None, None].to(y.device)


def variants() -> dict[str, tuple]:
    v = {f"RL N={n}": ("rl", n, 0.0) for n in (5, 10, 20, 50, 100)}
    v.update(
        {
            f"RL-TV λ={lt} N={n}": ("rl", n, lt)
            for lt, n in itertools.product((0.002, 0.005, 0.01, 0.02), (20, 50, 100))
        }
    )
    v["Wiener"] = ("wiener", 0, 0.0)
    return v


@torch.no_grad()
def evaluate(run, sets, gt_dir: Path, spec: np.ndarray, vs: dict, smoke: bool) -> dict:
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    out = {}
    for name, paths, sig, noise in sets:
        sc.acc.clear()
        t = run.sigma_to_t(sig)
        for p in paths[: 2 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to("cuda")
            gt = load_gray(gt_dir / f"{p.stem}.jpg", (100, 100))
            for k, (kind, n, lt) in vs.items():
                x = rl(run.r.d, y, t, n, lt) if kind == "rl" else wiener(y, sig, noise, spec)
                sc.add(k, gt[c, c], to_uint8(x[0])[c, c])
        out[name] = sc.means()
        print(f"  {name} 完了", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = jt.Runner("cuda")
    vs = variants()
    val_sets = [
        (
            n,
            ps[: tc.VAL_PER_SET],
            s,
            0.0 if "ノイズ 0.0" in n else 0.05 if "ノイズ 0.05" in n else 0.02,
        )
        for n, ps, s in tc.val_sets()
    ]
    spec = mean_spectrum(
        [
            load_gray(tc.VAL_GT / f"{p.stem}.jpg", (100, 100)) / 127.5 - 1
            for _, ps, _, _ in val_sets
            for p in ps
        ]
    )
    val = evaluate(run, val_sets, tc.VAL_GT, spec, vs, a.smoke)
    avg = {k: np.mean([val[s][k][:3] for s in val], axis=0).tolist() for k in vs}
    families = {
        "RL": [k for k in vs if k.startswith("RL N")],
        "RL-TV": [k for k in vs if k.startswith("RL-TV")],
        "Wiener": ["Wiener"],
    }
    sel = {}
    for fam, ks in families.items():
        best = max(avg[k][0] for k in ks)
        sel[fam] = min((k for k in ks if avg[k][0] >= best - PSNR_TOL), key=lambda k: avg[k][2])
    test_sets = [s for s in jt.test_sets()[:8] if s[2] is not None]
    chosen = {k: vs[k] for k in dict.fromkeys(list(sel.values()) + ["RL N=20"])}
    test = evaluate(run, test_sets, tc.EDD_GT, spec, chosen, a.smoke)
    res = {"val_avg": avg, "selected": sel, "test": test}
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (OUT / f"result{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    L = [
        "# 古典的な理想条件の比較手法を強くする（2026-12-01、§92）",
        "",
        "選んだ設定（検証用 160 枚の平均、PSNR が最良から 0.1 dB 以内で LPIPS 最小）: "
        + "、".join(f"{f} → {k}" for f, k in sel.items()),
        "",
        "## 検証用（平均 PSNR / LPIPS）",
        "",
        "| 設定 | PSNR / LPIPS |",
        "|---|---|",
    ] + [f"| {k} | {v[0]:.2f} / {v[2]:.4f} |" for k, v in avg.items()]
    L += [
        "",
        "## テスト（PSNR / LPIPS。今の比較手法は RL N=20）",
        "",
        "| 集合 | " + " | ".join(chosen) + " |",
        "|---|" + "---|" * len(chosen),
    ]
    for s, m in test.items():
        L.append(f"| {s} | " + " | ".join(f"{m[k][0]:.2f} / {m[k][2]:.4f}" for k in chosen) + " |")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
