"""ボケの強さ（PSF の σ）推定の改善（強いボケでの過小推定の対策）。

前回（experiments/2026-10-04_blind_psf.py）の E3 は、真の σ=2.0 を 1.76 ± 0.27 と過小推定した。
仮説: 1 回の予測 x̂0 にボケが残っていると、観測に合わせるための再ぼかし量が小さく見え、t が過小になる。

比べる推定法（すべて既存の重み、T=50）:
  E3-k : x̂0 = R(y, t) と t = argmin ‖D(x̂0, t) − y‖ を交互に k 回（k = 1..8 を記録）
  E4-k : x̂0 の代わりに t から 5 ステップ復元した画像（λ=0.5、RL なし）を使う（k = 1..4）
  S    : ネットワークを使わないスペクトル当てはめ。動径平均パワースペクトルを
         P(f) = A·f^(−γ)·exp(−4π²σ²f²) + N0 でフィット。γ はクリーンな val 画像から推定、
         N0 は推定ノイズ（deblur.noise）から計算
  E3cal: E3-k の推定値を val で学んだ単調な補正（区分線形）で真の σ に写す。
         補正の当てはめと評価は val を 2 分割した交差検証で行う
val（40 枚 × σ 6 段階）で平均絶対誤差が最小の推定法を選び、テスト（40 枚）で復元を比較する。

実行: python experiments/2026-10-04_psf_estimator.py
出力: results/psf_estimator_2026-10-04.md
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from deblur.data import list_images, to_uint8  # noqa: E402
from deblur.degrade import degrade_folder  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr, ssim  # noqa: E402
from deblur.models import Unet  # noqa: E402
from deblur.noise import estimate_noise_std  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

CKPT = ROOT / "checkpoints_transu-net/checkpoint_50.pt"
SIGMAS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
NOISE = 0.02
T = 50
STEPS, CARRY, ALPHA, RL_ITERS = 5, 0.5, 0.5, 10
E3_MAX, E4_MAX = 8, 4
SIG_T = np.linspace(0.02, 2.0, T)


def ensure_data() -> None:
    """σ ごとの劣化画像（前回の一覧 val_blind40 / edd_blind40 を使う）。"""
    for s in SIGMAS:
        for name, src, lst in (
            ("val", Path("data/train_images"), ROOT / "splits/val_blind40.txt"),
            ("edd", ROOT / "data/EDD2020/originalImages", ROOT / "splits/edd_blind40.txt"),
        ):
            out = ROOT / f"derived/blind_{name}_sigma{s}_noise{NOISE}"
            if not out.exists():
                degrade_folder(src, out, s, NOISE, seed=0, files=lst)


def to_tensor(img: np.ndarray, dev: str) -> torch.Tensor:
    """uint8 → [-1,1] の (1,1,H,W)。"""
    return torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)[None, None].to(dev)


# ---------------- スペクトル当てはめ ----------------
def radial_power(img01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hann 窓をかけた動径平均パワースペクトル（周波数は cycles/pixel）。"""
    h, w = img01.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    x = (img01 - img01.mean()) * win
    p = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2 / (win**2).sum()
    fy, fx = np.meshgrid(
        np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij"
    )
    r = np.sqrt(fx**2 + fy**2)
    bins = np.linspace(0.02, 0.5, 40)
    idx = np.digitize(r.ravel(), bins)
    f, pw = [], []
    for i in range(1, len(bins)):
        m = idx == i
        if m.any():
            f.append(r.ravel()[m].mean())
            pw.append(p.ravel()[m].mean())
    return np.array(f), np.array(pw)


def fit_gamma(clean_files: list[Path]) -> float:
    """クリーン画像（100×100 に縮小）の平均スペクトル傾き γ（P ∝ f^−γ）。"""
    from PIL import Image

    slopes = []
    for f in clean_files:
        img = (
            np.asarray(
                Image.open(f).convert("L").resize((100, 100), Image.BILINEAR), dtype=np.float64
            )
            / 255
        )
        fr, pw = radial_power(img)
        m = (fr > 0.03) & (fr < 0.3)
        slopes.append(-np.polyfit(np.log(fr[m]), np.log(pw[m]), 1)[0])
    return float(np.median(slopes))


def spectral_sigma(img_uint8: np.ndarray, gamma: float, noise_std11: float) -> float:
    """スペクトル当てはめで σ を推定する。"""
    img = img_uint8.astype(np.float64) / 255.0
    f, p = radial_power(img)
    n0 = (noise_std11 / 2.0) ** 2 + ((1 / 255) ** 2) / 12  # [0,1] 尺度のノイズ分散＋量子化

    def resid(params: np.ndarray) -> np.ndarray:
        log_a, sigma = params
        model = np.exp(log_a) * f ** (-gamma) * np.exp(-4 * np.pi**2 * sigma**2 * f**2) + n0
        return np.log(model) - np.log(p)

    best = None
    for s0 in (0.5, 1.0, 1.5, 2.0):
        r = least_squares(
            resid, x0=[np.log(p[0] * f[0] ** gamma), s0], bounds=([-50, 0.01], [50, 4.0])
        )
        if best is None or r.cost < best.cost:
            best = r
    return float(best.x[1])


# ---------------- ネットワークを使う推定 ----------------
class Estimator:
    """E3 / E4 の推定と、復元。"""

    def __init__(self, dev: str) -> None:
        self.dev = dev
        self.model = Unet().to(dev).eval()
        self.model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
        self.d = BlurringDiffusion(0.02, 2.0, T, device=dev)
        self.blurred_cache: dict[int, torch.Tensor] = {}

    def predict(self, y: torch.Tensor, t: int) -> torch.Tensor:
        p = self.model(y, torch.full((1,), t, dtype=torch.long, device=self.dev))
        s = torch.clamp(torch.quantile(p.abs().view(1, -1), 0.99, dim=1)[0], min=1.0)
        return torch.clamp(p, -s, s) / s

    def best_t(self, x0: torch.Tensor, y: torch.Tensor) -> int:
        ts = torch.arange(T, device=self.dev)
        xb = x0.repeat(T, 1, 1, 1)
        err = ((self.d.blur(xb, ts) - y) ** 2).flatten(1).mean(1)
        return int(torch.argmin(err).item())

    @torch.no_grad()
    def e3_path(self, y: torch.Tensor) -> list[int]:
        t, path = T - 1, []
        for _ in range(E3_MAX):
            t = self.best_t(self.predict(y, t), y)
            path.append(t)
        return path

    @torch.no_grad()
    def e4_path(self, y: torch.Tensor) -> list[int]:
        t, path = T - 1, []
        for _ in range(E4_MAX):
            x = self.d.restore(self.model, y, 0.0, 1, num_steps=STEPS, carry=CARRY, start_t=t)
            t = self.best_t(x, y)
            path.append(t)
        return path

    @torch.no_grad()
    def restore(self, y: torch.Tensor, start_t: int | None) -> np.ndarray:
        out = self.d.restore(
            self.model, y, ALPHA, RL_ITERS, num_steps=STEPS, carry=CARRY, start_t=start_t
        )
        return to_uint8(out[0])


def fit_calibration(est: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """推定値 → 真の値の単調な区分線形の補正（推定値の区間ごとの真の値の平均）。"""
    order = np.argsort(est)
    est, true = est[order], true[order]
    knots_x = np.quantile(est, np.linspace(0, 1, 8))
    knots_y = np.array(
        [
            true[(est >= a) & (est <= b)].mean()
            for a, b in zip(knots_x[:-1], knots_x[1:], strict=True)
        ]
    )
    centers = (knots_x[:-1] + knots_x[1:]) / 2
    knots_y = np.maximum.accumulate(knots_y)  # 単調にする
    return centers, knots_y


def apply_calibration(cal: tuple[np.ndarray, np.ndarray], est: np.ndarray) -> np.ndarray:
    return np.interp(est, cal[0], cal[1])


def main() -> None:
    set_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ensure_data()
    e = Estimator(dev)
    val_names = [
        n.strip()
        for n in (ROOT / "splits/val_blind40.txt").read_text(encoding="utf-8").splitlines()
        if n.strip() and not n.startswith("#")
    ]
    gamma = fit_gamma([Path("data/train_images") / n for n in val_names])
    print(f"γ = {gamma:.3f}", flush=True)

    # ---- val で推定 ----
    rec: dict[str, list[float]] = {}
    true_all: list[float] = []
    for s in SIGMAS:
        for f in list_images(ROOT / f"derived/blind_val_sigma{s}_noise{NOISE}"):
            img = load_gray(f)
            y = to_tensor(img, dev)
            true_all.append(s)
            for k, t in enumerate(e.e3_path(y), 1):
                rec.setdefault(f"E3-{k}", []).append(SIG_T[t])
            for k, t in enumerate(e.e4_path(y), 1):
                rec.setdefault(f"E4-{k}", []).append(SIG_T[t])
            rec.setdefault("S", []).append(
                spectral_sigma(img, gamma, float(estimate_noise_std(y)[0]))
            )
        print(f"val σ={s} 完了", flush=True)
    true = np.array(true_all)
    # E3 の補正（val を 2 分割した交差検証）
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(true))
    halves = (perm[: len(true) // 2], perm[len(true) // 2 :])
    for key in ("E3-3", "E3-8"):
        est = np.array(rec[key])
        cv = np.empty_like(est)
        for a, b in (halves, halves[::-1]):
            cv[b] = apply_calibration(fit_calibration(est[a], true[a]), est[b])
        rec[f"{key}+補正"] = list(cv)

    def table(keys: list[str]) -> list[str]:
        lines = [
            "| 推定法 | " + " | ".join(f"σ={s}" for s in SIGMAS) + " | 平均絶対誤差 |",
            "|---|" + "---|" * (len(SIGMAS) + 1),
        ]
        for key in keys:
            est = np.array(rec[key])
            cells = [f"{est[true == s].mean():.2f} ± {est[true == s].std():.2f}" for s in SIGMAS]
            lines.append(
                f"| {key} | " + " | ".join(cells) + f" | {np.abs(est - true).mean():.3f} |"
            )
        return lines

    keys = (
        [f"E3-{k}" for k in range(1, E3_MAX + 1)]
        + [f"E4-{k}" for k in range(1, E4_MAX + 1)]
        + ["S", "E3-3+補正", "E3-8+補正"]
    )
    val_lines = table(keys)
    for ln in val_lines:
        print(ln, flush=True)
    mae = {k: np.abs(np.array(rec[k]) - true).mean() for k in keys}
    best = min(mae, key=mae.get)
    print(f"選んだ推定法: {best}", flush=True)
    final_cal = None
    if best.endswith("+補正"):
        base = best.replace("+補正", "")
        final_cal = fit_calibration(np.array(rec[base]), true)  # val 全体で当てはめ直す

    def estimate(img: np.ndarray, y: torch.Tensor, name: str) -> float:
        base = name.replace("+補正", "")
        if base == "S":
            return spectral_sigma(img, gamma, float(estimate_noise_std(y)[0]))
        kind, k = base.split("-")
        path = e.e3_path(y) if kind == "E3" else e.e4_path(y)
        sig = SIG_T[path[int(k) - 1]]
        if name.endswith("+補正"):
            sig = float(apply_calibration(final_cal, np.array([sig]))[0])
        return float(sig)

    def sigma_to_t(sig: float) -> int:
        return int(np.argmin(np.abs(SIG_T - sig)))

    # ---- テストで復元 ----
    lp = LPIPSMetric(dev)
    res = [
        "| 真の σ | 方法 | 推定 σ（平均 ± 標準偏差） | PSNR↑ | SSIM↑ | LPIPS↓ |",
        "|---|---|---|---|---|---|",
    ]
    for s in SIGMAS:
        scores: dict[str, list[tuple[float, float, float]]] = {}
        ests: dict[str, list[float]] = {"E3-3（前回）": [], best: []}
        for f in list_images(ROOT / f"derived/blind_edd_sigma{s}_noise{NOISE}"):
            img = load_gray(f)
            y = to_tensor(img, dev)
            gt = load_gray(ROOT / f"data/EDD2020/originalImages/{f.stem}.jpg", img.shape[::-1])
            s_old = float(SIG_T[e.e3_path(y)[2]])
            s_new = estimate(img, y, best)
            ests["E3-3（前回）"].append(s_old)
            ests[best].append(s_new)
            outs = {
                "ボケ入力": img,
                "固定 σ=2.0（従来）": e.restore(y, None),
                "真の σ（上限）": e.restore(y, sigma_to_t(s)),
                "E3-3（前回）": e.restore(y, sigma_to_t(s_old)),
                f"{best}（改善）": e.restore(y, sigma_to_t(s_new)),
            }
            for name, o in outs.items():
                scores.setdefault(name, []).append((psnr(gt, o), ssim(gt, o), lp(gt, o)))
        for name, v in scores.items():
            a = np.array(v).mean(0)
            key = name.replace("（改善）", "")
            est = f"{np.mean(ests[key]):.2f} ± {np.std(ests[key]):.2f}" if key in ests else ""
            res.append(f"| {s} | {name} | {est} | {a[0]:.2f} | {a[1]:.4f} | {a[2]:.4f} |")
            print(res[-1], flush=True)

    lines = [
        "# ボケの強さの推定の改善（2026-10-04）",
        "",
        f"既存の重み（T=50）、ノイズ {NOISE}、val 40 枚・テスト 40 枚 × σ {len(SIGMAS)} 段階。復元は {STEPS} ステップ・λ={CARRY}・α={ALPHA}。",
        f"スペクトル当てはめの γ（クリーンな val 画像から推定）= {gamma:.3f}。スクリプト: `experiments/2026-10-04_psf_estimator.py`",
        "",
        f"## 1. 推定の精度（val、推定 σ の平均 ± 標準偏差）→ {best} を選択",
        "",
        "E3-k / E4-k の k はくり返し回数。+補正 は val を 2 分割した交差検証での値。",
        "",
        *val_lines,
        "",
        "## 2. 復元の比較（テスト）",
        "",
        *res,
    ]
    out = ROOT / "results/psf_estimator_2026-10-04.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✅ {out}")


if __name__ == "__main__":
    main()
