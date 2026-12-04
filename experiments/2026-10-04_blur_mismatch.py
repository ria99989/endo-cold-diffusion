"""ボケの種類がガウシアンでない場合の PSF 推定付き RL-DC の評価（実験 a、学習し直しなし）。

モデル・推定法・RL-DC はすべて「等方なガウシアンボケ」を前提にしている。実際の内視鏡では動きボケなど
ガウシアン以外のボケが起きるので、前提が外れたときの性能を測る。

条件（テスト 40 枚 splits/edd_blind40.txt、ノイズ 0.02、各画像の角度は画像名から決まる乱数）:
  iso1.5     : 等方なガウシアン σ=1.5（比較の基準。前提どおり）
  aniso2.0_0.75 / aniso1.5_1.0 : 楕円のガウシアン（長軸 σ, 短軸 σ）、角度はランダム
  motion5 / motion9 / motion13 : 直線の動きボケ（長さ 5 / 9 / 13 px、100×100 の画像上）、角度はランダム

比べるもの:
  ボケ入力 / 固定 σ=2.0（従来）/ 推定 σ（E3-3、提案）/
  最良のガウシアン（7 段階の σ から正解画像で選んだ上限。手法ではなく「ガウシアンで近似した場合の限界」）/
  古典 RL・真の PSF（PSF を正確に知っている場合の参考、10 回）

実行: python experiments/2026-10-04_blur_mismatch.py
出力: results/blur_mismatch_2026-10-04.md、劣化画像は derived/blur_mismatch/<条件>/（角度は angles.csv）
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from skimage.restoration import richardson_lucy  # noqa: E402

from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr, ssim  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "psfest", ROOT / "experiments/2026-10-04_psf_estimator.py"
)
psfest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(psfest)

NOISE = 0.02
KSIZE = 31
GRID_T = (12, 18, 24, 30, 37, 43, 49)  # σ ≈ 0.51, 0.75, 1.0, 1.23, 1.51, 1.76, 2.0
CONDITIONS = {
    "iso1.5": ("gauss", 1.5, 1.5),
    "aniso2.0_0.75": ("gauss", 2.0, 0.75),
    "aniso1.5_1.0": ("gauss", 1.5, 1.0),
    "motion5": ("motion", 5, None),
    "motion9": ("motion", 9, None),
    "motion13": ("motion", 13, None),
}
GT_DIR = ROOT / "data/EDD2020/originalImages"
OUT_DIR = ROOT / "derived/blur_mismatch"


def gauss_kernel(s_major: float, s_minor: float, theta: float) -> np.ndarray:
    """回転した楕円ガウシアン（KSIZE×KSIZE、和 1）。"""
    r = np.arange(KSIZE) - KSIZE // 2
    yy, xx = np.meshgrid(r, r, indexing="ij")
    c, s = math.cos(theta), math.sin(theta)
    u = c * xx + s * yy
    v = -s * xx + c * yy
    k = np.exp(-(u**2) / (2 * s_major**2) - (v**2) / (2 * s_minor**2))
    return k / k.sum()


def motion_kernel(length: float, theta: float) -> np.ndarray:
    """中心を通る長さ length の直線（双線形で細かく打点、和 1）。"""
    k = np.zeros((KSIZE, KSIZE))
    c0 = KSIZE // 2
    for s in np.linspace(-length / 2, length / 2, 400):
        x, y = c0 + s * math.cos(theta), c0 + s * math.sin(theta)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                k[y0 + dy, x0 + dx] += wy * wx
    return k / k.sum()


def make_kernel(cond: str, name: str) -> tuple[np.ndarray, float]:
    """条件と画像名からカーネルと角度（度）を作る。"""
    kind, a, b = CONDITIONS[cond]
    rng = np.random.default_rng(zlib.crc32(f"{cond}/{name}".encode()))
    theta = float(rng.uniform(0, math.pi))
    if kind == "gauss":
        return gauss_kernel(a, b, theta), math.degrees(theta)
    return motion_kernel(a, theta), math.degrees(theta)


def degrade(x: torch.Tensor, kernel: np.ndarray, name: str, cond: str) -> np.ndarray:
    """[-1,1] の (1,1,H,W) を reflect パディングして畳み込み、ノイズを加えて uint8 にする。"""
    k = torch.from_numpy(kernel).float()[None, None]
    p = KSIZE // 2
    y = F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k)
    g = torch.Generator().manual_seed(zlib.crc32(f"noise/{cond}/{name}".encode()))
    y = y + torch.randn(y.shape, generator=g) * NOISE
    return to_uint8(y[0])


def classic_rl(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """古典 RL（真の PSF、10 回、reflect パディング）。"""
    p = KSIZE // 2
    x = np.pad(img.astype(np.float64) / 255.0, p, mode="reflect")
    out = richardson_lucy(np.clip(x, 1e-6, 1), kernel, num_iter=10, clip=True)[p:-p, p:-p]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def main() -> None:
    set_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    est = psfest.Estimator(dev)
    lp = LPIPSMetric(dev)
    sig_t = psfest.SIG_T
    names = [p.name for p in read_file_list(GT_DIR, ROOT / "splits/edd_blind40.txt")]

    lines = [
        "| 条件 | 方法 | 推定 σ（平均 ± 標準偏差） | PSNR↑ | SSIM↑ | LPIPS↓ |",
        "|---|---|---|---|---|---|",
    ]
    for cond in CONDITIONS:
        cdir = OUT_DIR / cond
        cdir.mkdir(parents=True, exist_ok=True)
        angles = []
        scores: dict[str, list[tuple[float, float, float]]] = {}
        est_sig, best_sig = [], []
        for name in names:
            stem = Path(name).stem
            x = load_image(GT_DIR / name, 100).unsqueeze(0)
            kernel, deg = make_kernel(cond, stem)
            angles.append((stem, round(deg, 2)))
            y_img = degrade(x, kernel, stem, cond)
            Image.fromarray(y_img, mode="L").save(cdir / f"{stem}.png")
            gt = load_gray(GT_DIR / name, y_img.shape[::-1])
            y = psfest.to_tensor(y_img, dev)

            t_hat = est.e3_path(y)[2]
            est_sig.append(float(sig_t[t_hat]))
            grid = {t: est.restore(y, t) for t in GRID_T}
            best_t = max(GRID_T, key=lambda t: psnr(gt, grid[t]))
            best_sig.append(float(sig_t[best_t]))
            outs = {
                "ボケ入力": y_img,
                "固定 σ=2.0（従来）": grid[49],
                "推定 σ（E3-3、提案）": est.restore(y, t_hat),
                "最良のガウシアン（上限）": grid[best_t],
                "古典 RL・真の PSF（参考）": classic_rl(y_img, kernel),
            }
            for m, o in outs.items():
                scores.setdefault(m, []).append((psnr(gt, o), ssim(gt, o), lp(gt, o)))
        with open(cdir / "angles.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "angle_deg"])
            w.writerows(angles)
        for m, v in scores.items():
            a = np.array(v).mean(0)
            s = ""
            if m.startswith("推定"):
                s = f"{np.mean(est_sig):.2f} ± {np.std(est_sig):.2f}"
            elif m.startswith("最良"):
                s = f"{np.mean(best_sig):.2f} ± {np.std(best_sig):.2f}"
            lines.append(f"| {cond} | {m} | {s} | {a[0]:.2f} | {a[1]:.4f} | {a[2]:.4f} |")
            print(lines[-1], flush=True)

    doc = [
        "# ガウシアン以外のボケでの評価（実験 a、2026-10-04）",
        "",
        f"既存の重み（T=50）、5 ステップ・λ=0.5・α=0.5・RL-DC 反復 10。ノイズ {NOISE}。テスト 40 枚（splits/edd_blind40.txt）。",
        "角度は画像ごとにランダム（derived/blur_mismatch/<条件>/angles.csv）。"
        "最良のガウシアンは σ 7 段階から正解画像で選んだ上限で、手法ではない。",
        "スクリプト: `experiments/2026-10-04_blur_mismatch.py`",
        "",
        *lines,
    ]
    out = ROOT / "results/blur_mismatch_2026-10-04.md"
    out.write_text("\n".join(doc) + "\n", encoding="utf-8")
    print(f"✅ {out}")


if __name__ == "__main__":
    main()
