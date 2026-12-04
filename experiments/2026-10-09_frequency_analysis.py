"""細い構造（血管など）がどこまで復元できるかの分析（2026-10-09）。

1. 周波数ごとの復元の忠実さ: 復元画像と正解の Fourier ring correlation（FRC）と、復元画像の周波数ごとのパワー比を、
   線形の Wiener フィルタの理論値（観測に残っている情報だけで決まる目安）と並べる。
   FRC は正解との相関（0〜1）で、パワー比が 1 に近いのに FRC が 0 に近い周波数は「正解と無関係な細部（描き足し・雑音）」。
2. 細い血管が写った画像で、ボケの強さごとの復元画像を並べた図。

劣化は experiments/2026-10-08_unet_arch_eval.py と同じ（ガウスボケ σ_t＋ノイズ 0.02、8bit、真の t、画像ごとに固定の乱数）。
画像は val_select の 100 枚（学習に不使用）。図 2 の 2 枚は、細い血管がはっきり写っているものを目で選んだ（--stems で変更可）。

Wiener の理論値: 周波数ごとの正解のパワー S（val 100 枚のリング平均）、ボケの MTF H=exp(−2π²σ²f²)、
雑音のパワー N（ノイズ 0.02 と 8bit 量子化）から、線形の最適な推定 G=HS/(H²S+N) の期待 FRC とパワー比を求める。
非線形の事前知識を持つネットワークは原理的にこれを少し上回りうるので、厳密な上限ではなく目安として扱う。

実行: python experiments/2026-10-09_frequency_analysis.py
出力: results/frequency_2026-10-09.md、figures/frequency_frc_2026-10-09.{pdf,png,tif}、
      figures/vessel_examples_2026-10-09.{pdf,png,tif}
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.blur_estimate import predict_clipped  # noqa: E402
from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.metrics import psnr  # noqa: E402
from deblur.models import Unet, build_model  # noqa: E402
from deblur.plotting import CYCLE, FIG_WIDTH, MARKERS, apply_paper_style, save_figure  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "arch_eval", ROOT / "experiments/2026-10-08_unet_arch_eval.py"
)
arch_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arch_eval)

TS = [12, 24, 49]  # σ ≈ 0.50, 0.99, 2.00
NOISE = arch_eval.NOISE
QUANT = (2 / 255) / np.sqrt(12)  # 8bit 量子化の標準偏差（[-1,1] 尺度）
N = 100
STEMS = ["cju34m7h536wq0988xz7gx79v", "e030354a-3061-4828-9b0e-5a25cf036178"]
REPORT = ROOT / "results/frequency_2026-10-09.md"
FIG_FRC = ROOT / "figures/frequency_frc_2026-10-09"
FIG_VESSEL = ROOT / "figures/vessel_examples_2026-10-09"

# 手法: (表示名, 関数(models, d, y, t) -> x̂)
METHODS = {
    "Imp. TransUNet, 1 step": lambda m, d, y, t: predict_clipped(m["u6"], y, t),
    "Imp. TransUNet, 5 steps": lambda m, d, y, t: d.restore(
        m["u6"], y, 0.0, 10, num_steps=5, carry=1.0, start_t=t
    ),
    "Imp. TransUNet, 5 steps + RL-DC": lambda m, d, y, t: d.restore(
        m["u6"], y, 0.5, 10, num_steps=5, carry=1.0, start_t=t
    ),
    "TC-NAFNet, 5 steps": lambda m, d, y, t: d.restore(
        m["n0"], y, 0.0, 10, num_steps=5, carry=1.0, start_t=t
    ),
    "Orig. TransUNet, 5 steps + RL-DC": lambda m, d, y, t: d.restore(
        m["orig"], y, 0.5, 10, num_steps=5, carry=1.0, start_t=t
    ),
}


def load_models(dev: str) -> dict[str, torch.nn.Module]:
    models = {}
    for key, name in (("u6", "arch_u6_all"), ("n0", "arch_n0_tcnafnet")):
        run = arch_eval.find_run(name)
        cfg = load_config(run / "config.yaml")
        m = build_model(cfg.model.arch, 1, cfg.model.kwargs).to(dev).eval()
        m.load_state_dict(
            torch.load(run / "checkpoints/last.pt", map_location=dev, weights_only=True)
        )
        models[key] = m
    m = Unet().to(dev).eval()
    m.load_state_dict(
        torch.load(
            ROOT / "checkpoints_transu-net/checkpoint_50.pt", map_location=dev, weights_only=True
        )
    )
    models["orig"] = m
    return models


# 周波数の座標（周期/画素）とリング番号（0〜50、f = r/100）
_f = np.fft.fftfreq(N)
FREQ = np.sqrt(_f[:, None] ** 2 + _f[None, :] ** 2)
RING = np.minimum(np.round(FREQ * N).astype(int), N // 2)
N_RING = N // 2 + 1
WIN = np.outer(np.hanning(N), np.hanning(N))


def spectrum(img: np.ndarray) -> np.ndarray:
    return np.fft.fft2((img - img.mean()) * WIN)


def ring_sum(a: np.ndarray) -> np.ndarray:
    return np.bincount(RING.ravel(), weights=a.ravel(), minlength=N_RING)


class Acc:
    """リングごとの Σ Re(F_r F_g*)、Σ|F_r|²、Σ|F_g|²。"""

    def __init__(self) -> None:
        self.cross = np.zeros(N_RING)
        self.pr = np.zeros(N_RING)
        self.pg = np.zeros(N_RING)

    def add(self, fr: np.ndarray, fg: np.ndarray) -> None:
        self.cross += ring_sum((fr * fg.conj()).real)
        self.pr += ring_sum(np.abs(fr) ** 2)
        self.pg += ring_sum(np.abs(fg) ** 2)

    def frc(self) -> np.ndarray:
        return self.cross / np.sqrt(self.pr * self.pg + 1e-30)

    def power_ratio(self) -> np.ndarray:
        return self.pr / (self.pg + 1e-30)


def wiener_theory(gt_specs: list[np.ndarray], sigma: float) -> Acc:
    """線形 Wiener 推定の期待値（cross = G·H·|F_g|²、pr = G²(H²|F_g|² + N)）をリングごとに積算する。"""
    pg = np.stack([np.abs(s) ** 2 for s in gt_specs])
    s_mean = (ring_sum(pg.mean(0)) / np.bincount(RING.ravel(), minlength=N_RING))[RING]
    h = np.exp(-2 * np.pi**2 * sigma**2 * FREQ**2)
    n = (NOISE**2 + QUANT**2) * (WIN**2).sum()
    g = h * s_mean / (h**2 * s_mean + n)
    acc = Acc()
    for p in pg:
        acc.cross += ring_sum(g * h * p)
        acc.pr += ring_sum(g**2 * (h**2 * p + n))
        acc.pg += ring_sum(p)
    return acc


def crossing(freq: np.ndarray, curve: np.ndarray, level: float) -> float:
    """curve が初めて level を下回る周波数（線形補間）。下回らなければ最大周波数。"""
    for i in range(1, len(curve)):
        if curve[i] < level <= curve[i - 1]:
            return float(
                freq[i - 1]
                + (curve[i - 1] - level) / (curve[i - 1] - curve[i]) * (freq[i] - freq[i - 1])
            )
    return float(freq[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs=2, default=STEMS)
    args = ap.parse_args()
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    models = load_models(dev)
    d = BlurringDiffusion(0.02, 2.0, 50, device=dev)
    paths = read_file_list("data/train_images", ROOT / "splits/val_select.txt")
    freq = np.arange(N_RING) / N
    sigmas = {t: float(d.sigmas[t]) for t in TS}

    # ---- 1. 周波数ごとの FRC とパワー比 ----
    accs = {t: {k: Acc() for k in ["Blurry input", *METHODS]} for t in TS}
    psnrs = {t: {k: [] for k in ["Blurry input", *METHODS]} for t in TS}
    gt_specs = []
    with torch.no_grad():
        for i, p in enumerate(paths):
            x = load_image(p, 100).unsqueeze(0).to(dev)
            g = x[0, 0].cpu().numpy().astype(np.float64)
            fg = spectrum(g)
            gt_specs.append(fg)
            gt8 = to_uint8(x[0])
            for t in TS:
                y = arch_eval.degrade(d, x, t, p.stem)
                outs = {"Blurry input": y} | {k: f(models, d, y, t) for k, f in METHODS.items()}
                for k, o in outs.items():
                    o = o.clamp(-1, 1)
                    accs[t][k].add(spectrum(o[0, 0].cpu().numpy().astype(np.float64)), fg)
                    psnrs[t][k].append(psnr(gt8, to_uint8(o[0])))
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(paths)}", flush=True)
    theory = {t: wiener_theory(gt_specs, sigmas[t]) for t in TS}

    apply_paper_style("thesis")
    fig, axes = plt.subplots(2, len(TS), figsize=(FIG_WIDTH["double"], 4.0), sharex=True)
    for c, t in enumerate(TS):
        ax_f, ax_p = axes[0, c], axes[1, c]
        ax_f.plot(freq, theory[t].frc(), "k--", lw=1.2, label="Linear Wiener (reference)")
        ax_p.plot(freq, theory[t].power_ratio(), "k--", lw=1.2)
        for j, k in enumerate(["Blurry input", *METHODS]):
            st = dict(
                color=CYCLE[(j - 1) % len(CYCLE)] if j else "0.6",
                lw=1.0,
                marker=MARKERS[j % len(MARKERS)],
                markevery=5,
                ms=3,
            )
            ax_f.plot(freq, accs[t][k].frc(), label=k, **st)
            ax_p.plot(freq, accs[t][k].power_ratio(), **st)
        ax_f.axhline(0.5, color="0.8", lw=0.6, zorder=0)
        ax_f.set_title(f"σ = {sigmas[t]:.2f}")
        ax_f.set_ylim(-0.05, 1.02)
        ax_p.set_yscale("log")
        ax_p.set_ylim(1e-4, 3)
        ax_p.axhline(1.0, color="0.8", lw=0.6, zorder=0)
        ax_p.set_xlabel("Spatial frequency (cycles/pixel)")
        ax_p.set_xlim(0, 0.5)
        # 線の幅 w 画素の構造の主な周波数は約 1/(2w)
        sec = ax_f.secondary_xaxis("top", functions=(lambda f: f, lambda f: f))
        sec.set_xticks([0.05, 0.125, 0.25, 0.5])
        sec.set_xticklabels(["10 px", "4 px", "2 px", "1 px"])
        sec.tick_params(labelsize=6, pad=1)
    axes[0, 0].set_ylabel("FRC with ground truth")
    axes[1, 0].set_ylabel("Power ratio (output / GT)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    fig.subplots_adjust(bottom=0.2, hspace=0.12, wspace=0.25, top=0.88)
    print("✅", save_figure(fig, FIG_FRC))
    plt.close(fig)

    lines = [
        "# 細い構造がどこまで復元できるか: 周波数ごとの分析（2026-10-09）",
        "",
        "スクリプト: `experiments/2026-10-09_frequency_analysis.py`。val_select 100 枚（学習に不使用）、"
        "ガウスボケ σ＋ノイズ 0.02（8bit）、真の t。図: `figures/frequency_frc_2026-10-09.png`。",
        "",
        "- 改良 TransUNet（u6）と時刻条件付き NAFNet（n0）は 6 エポックの短い学習の重み。元の TransUNet は `checkpoint_50.pt`。",
        "- FRC（Fourier ring correlation）: 周波数ごとの復元画像と正解の相関。0.5 を下回る周波数を「忠実に戻せる限界」とする。",
        "- 線形 Wiener の値は観測に残った情報だけから決まる目安（ネットワークは事前知識で少し上回りうる）。",
        "- 「周期」は FRC=0.5 の周波数の逆数。幅 w 画素の線の主な成分は周期 2w 画素前後。",
        "",
        "## 1. FRC = 0.5 の周波数（周期/画素）と、それに当たる周期（画素）",
        "",
        "| 手法 | " + " | ".join(f"σ={sigmas[t]:.2f}" for t in TS) + " |",
        "|---|" + "---|" * len(TS),
    ]
    rows = [("Linear Wiener（目安）", {t: theory[t].frc() for t in TS})] + [
        (k, {t: accs[t][k].frc() for t in TS}) for k in ["Blurry input", *METHODS]
    ]
    for name, cs in rows:
        cells = []
        for t in TS:
            f05 = crossing(freq, cs[t], 0.5)
            cells.append(f"{f05:.3f}（{1 / f05:.1f} px）")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 2. 高い周波数（0.25〜0.5 周期/画素、幅 1〜2 画素の構造）の平均",
        "",
        "パワー比が FRC より大きいほど、正解と無関係な細部（描き足しや雑音）が多い。",
        "",
        "| 手法 | "
        + " | ".join(f"σ={sigmas[t]:.2f}: FRC / パワー比" for t in TS)
        + " | PSNR（"
        + " / ".join(f"σ={sigmas[t]:.2f}" for t in TS)
        + "） |",
        "|---|" + "---|" * (len(TS) + 1),
    ]
    hi = (freq >= 0.25) & (freq <= 0.5)
    for name, src in [("Linear Wiener（目安）", theory)] + [
        (k, {t: accs[t][k] for t in TS}) for k in ["Blurry input", *METHODS]
    ]:
        cells = [
            f"{src[t].frc()[hi].mean():.3f} / {src[t].power_ratio()[hi].mean():.3f}" for t in TS
        ]
        ps = "—" if src is theory else " / ".join(f"{np.mean(psnrs[t][name]):.2f}" for t in TS)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {ps} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("✅", REPORT)

    # ---- 2. 細い血管が写った画像の例 ----
    cols = ["Ground truth", "Blurry input", *METHODS]
    stems = args.stems
    by_stem = {p.stem: p for p in paths}
    nrow = len(stems) * len(TS)
    fig, axes = plt.subplots(nrow, len(cols), figsize=(FIG_WIDTH["double"], 1.27 * nrow))
    with torch.no_grad():
        for si, stem in enumerate(stems):
            x = load_image(by_stem[stem], 100).unsqueeze(0).to(dev)
            gt8 = to_uint8(x[0])
            for ti, t in enumerate(TS):
                r = si * len(TS) + ti
                y = arch_eval.degrade(d, x, t, stem)
                imgs = [gt8, to_uint8(y[0])] + [
                    to_uint8(f(models, d, y, t)[0]) for f in METHODS.values()
                ]
                for c, img in enumerate(imgs):
                    ax = axes[r, c]
                    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if r == 0:
                        ax.set_title(cols[c].replace(", ", ",\n", 1), fontsize=6.5)
                    if c >= 1:
                        ax.set_xlabel(f"{psnr(gt8, img):.2f} dB", fontsize=6, labelpad=1)
                axes[r, 0].set_ylabel(f"Image {si + 1}\nσ = {sigmas[t]:.2f}", fontsize=7)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.01, wspace=0.04, hspace=0.18)
    print("✅", save_figure(fig, FIG_VESSEL, artwork="combination"))


if __name__ == "__main__":
    main()
