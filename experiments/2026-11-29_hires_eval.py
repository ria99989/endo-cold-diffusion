"""高解像度・カラーの検証の評価（2026-11-29、査読者 1 の 2・査読者 3 の M4）。

テスト: derived/hr480/（experiments/2026-11-28_hires_data.py）の 480×480 の RGB。EDD2020 338 枚（主）、雑音 0.05 の 83 枚、
  中くらいのボケ（σ = 1.0 相当）の 83 枚、CVC-ColonDB 379 枚。val の 40 枚 × 2 は学習の収束の確認用（--val）。
重み: configs/*_hr256.yaml（256×256 の切り出しで 20 エポック、2026-11-28）。
方法:
  input、NAFNet（直接回帰）、条件付き DDPM 5・50 ステップ（DDIM、シード 0）、
  元の Cold Diffusion（CD: 推定した t̂、λ = 1、RL-DC なし）と提案手法（PM: 適応 λ ＋ ボケの強さに応じた RL-DC）、予測ネットワーク 2 つ。
  α・s0・τ は 100×100 で val から選んだ値をそのまま使う（s0 は 5.12 倍。時刻の番号で同じ位置）。
推論の仕方（tile は EDD2020 の主な集合と val だけ、条件付き DDPM は full だけ）: 学習は 256×256 なので、(full) 480×480 をそのまま入れる、(tile) 256×256 の重なりのある切り出しごとに入れて、
  なめらかな重みで足し合わせる（3×3 枚、位置 0・112・224）。推定ネットワークは (tile) では切り出しごとの推定の平均を使う。
  NAFNet の全体の平均を取る層（SCA）と改良 TransUNet の自己注意は、画像の大きさが学習と違うと振る舞いが変わりうる（Chu et al. 2022, TLC）ため両方を比べる。
評価: 端の 40 画素（100×100 の 8 画素に相当）を除いた中央 400×400 の RGB で PSNR・SSIM（色ごとの平均）・LPIPS（AlexNet）。

実行:
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-29_hires_eval.py [--smoke] [--val] [--report]
出力: results/hires_eval/per_image{,_val}{,_smoke}.json、results/hires_eval_2026-11-29{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.ddpm import ConditionalDDPM  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", (
    "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み・選んだ値）"
)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jt = _load("journal_tables", "2026-10-17_journal_tables.py")
tc, ri, nf, cd = jt.tc, jt.ri, jt.nf, jt.cd

DATA = ROOT / "derived/hr480"
OUT = ROOT / "results/hires_eval"
REPORT = ROOT / "results/hires_eval_2026-11-29.md"
SCALE = 5.12  # 学習のボケの強さの倍率（configs/*_hr256.yaml）
BORDER = 40
TILE, POS = 256, (0, 112, 224)
TEST_SETS = ("edd_main", "edd_noise0.05", "edd_sigma1.0", "cvc_main")
VAL_SETS = ("val_main", "val_sigma1.0")
TILE_SETS = ("edd_main", "val_main", "val_sigma1.0")  # 切り出しの推論も比べる集合
RUNS = {
    "estimator": "estimator_color_hr256",
    "unet_v2": "cold_unet_v2_color_hr256",
    "tcnaf_indep": "cold_nafnet_color_hr256",
    "nafnet": "nafnet_color_hr256",
    "ddpm": "cond_ddpm_color_hr256",
}
METHODS = {
    "input": "ボケ入力",
    "nafnet": "NAFNet（直接回帰）",
    "ddpm5": "条件付き DDPM 5 ステップ",
    "ddpm50": "条件付き DDPM 50 ステップ",
    "unet_v2_cd": "元の Cold Diffusion（改良 TransUNet）",
    "unet_v2": "提案手法（改良 TransUNet）",
    "tcnaf_indep_cd": "元の Cold Diffusion（時刻条件付き NAFNet）",
    "tcnaf_indep": "提案手法（時刻条件付き NAFNet）",
}


def find_run(name: str) -> Path:
    # 名前が完全に一致する run だけ（2026-12-01 修正: *_nafnet_color_hr256 が indi_nafnet_color_hr256 にも当たっていた）
    return sorted(p for p in (ROOT / "runs").glob(f"*_{name}") if p.name.split("_", 1)[1] == name)[
        -1
    ]


def load(key: str, dev: str) -> tuple[nn.Module, Path]:
    run = find_run(RUNS[key])
    cfg = load_config(run / "config.yaml")
    m = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    ck = run / "checkpoints" / ("ema_last.pt" if cfg.train.ema_decay > 0 else "last.pt")
    m.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
    return m, ck


class Tiled(nn.Module):
    """256×256 の重なりのある切り出しごとにネットワークを通し、なめらかな重みで足し合わせる（第 1 引数が画像、残りはそのまま）。"""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        w = torch.hann_window(TILE + 2, periodic=False)[1:-1]
        self.register_buffer("w", (w[:, None] * w[None, :]).clamp(min=1e-3), persistent=False)

    def forward(self, x: torch.Tensor, *rest):
        out = wsum = None
        for i in POS:
            for j in POS:
                o = self.net(x[..., i : i + TILE, j : j + TILE], *rest)
                if out is None:
                    out = x.new_zeros((*o.shape[:2], *x.shape[-2:]))
                    wsum = x.new_zeros((1, 1, *x.shape[-2:]))
                w = self.w.to(o.device)
                out[..., i : i + TILE, j : j + TILE] += o * w
                wsum[..., i : i + TILE, j : j + TILE] += w
        return out / wsum


class Runner:
    def __init__(self, dev: str) -> None:
        self.dev = dev
        self.m = {k: load(k, dev) for k in RUNS}
        self.d = BlurringDiffusion(0.02 * SCALE, 2.0 * SCALE, tc.T, device=dev)
        dc = load_config(find_run(RUNS["ddpm"]) / "config.yaml").diffusion
        self.dd = ConditionalDDPM(dc.ddpm_timesteps, dc.ddpm_beta_start, dc.ddpm_beta_end, dev)
        self.meta = {k: str(v[1].relative_to(ROOT)) for k, v in self.m.items()}

    def net(self, key: str, mode: str) -> nn.Module:
        n = self.m[key][0]
        return Tiled(n) if mode == "tile" else n

    def estimate(self, y: torch.Tensor, mode: str) -> tuple[int, float]:
        est = self.m["estimator"][0]
        if mode == "tile":
            outs = [est(y[..., i : i + TILE, j : j + TILE]) for i in POS for j in POS]
            out = torch.stack(outs).mean(0)
        else:
            out = est(y)
        t = int((out[0, 0].clamp(0, 1) * (tc.T - 1)).round())
        from deblur.models.estimator import NOISE_SCALE

        return t, float(out[0, 1].clamp(min=0) * NOISE_SCALE)

    @torch.no_grad()
    def run(self, y: torch.Tensor, mode: str) -> dict[str, torch.Tensor]:
        out = {"input": y, "nafnet": self.net("nafnet", mode)(y)}
        if (
            mode == "full"
        ):  # 条件付き DDPM の切り出しは 9 倍の時間がかかるので省く（試験運転で full と tile の差は小さい）
            for s in (5, 50):
                out[f"ddpm{s}"] = self.dd.sample(self.m["ddpm"][0], y, s, cd.gen(0))
        t_hat, n = self.estimate(y, mode)
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        lam = carry_from_noise(torch.tensor([n], device=self.dev), ri.STEPS, ri.TAU)
        for k in ("unet_v2", "tcnaf_indep"):
            net = self.net(k, mode)
            out[f"{k}_cd"] = ri.restore(net, self.d, y, t_hat, s_tot, 1.0, "RL-DC なし")[0]
            on = float(self.d.sigmas[t_hat]) >= nf.S0[k] * SCALE
            variant = f"最後は外す（α={nf.ALPHAS[k]}）" if on else "RL-DC なし"
            out[k] = ri.restore(net, self.d, y, t_hat, s_tot, lam, variant)[0]
        self.last = {"t_hat": t_hat, "noise_hat": n}
        return out


def load_rgb(path: Path, dev: str) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(a).permute(2, 0, 1)[None].contiguous().to(dev)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x[0].clamp(-1, 1).permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()


class Scorer:
    def __init__(self, dev: str) -> None:
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, gt: np.ndarray, img: np.ndarray) -> list[float]:
        c = slice(BORDER, -BORDER)
        g, p = gt[c, c], img[c, c]

        def t(a: np.ndarray) -> torch.Tensor:
            x = torch.from_numpy(a.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            return x.contiguous().to(self.dev)

        return [
            float(peak_signal_noise_ratio(g, p, data_range=255)),
            float(structural_similarity(g, p, data_range=255, channel_axis=2)),
            float(self.lp(t(g), t(p))),
        ]


def evaluate(sets: tuple[str, ...], smoke: bool, dev: str) -> dict:
    run = Runner(dev)
    sc = Scorer(dev)
    rows = []
    for s in sets:
        paths = sorted((DATA / s / "blurry").glob("*.png"))[: 2 if smoke else None]
        for p in paths:
            y = load_rgb(p, dev)
            gt = np.asarray(Image.open(DATA / s / "gt" / p.name).convert("RGB"))
            m, info = {}, {}
            for mode in ("full", "tile") if s in TILE_SETS else ("full",):
                for k, v in run.run(y, mode).items():
                    m[f"{mode}|{k}"] = sc(gt, to_u8(v))
                info[mode] = run.last
            rows.append({"set": s, "stem": p.stem, "m": m, "info": info})
        print(f"  {s} 完了（{len(paths)} 枚）", flush=True)
    res = {"meta": run.meta, "rows": rows}
    if sets == TEST_SETS:
        res["time"] = timing(
            run, sorted((DATA / "edd_main/blurry").glob("*.png"))[: 4 if smoke else 25], dev
        )
    return res


@torch.no_grad()
def timing(run: Runner, paths: list[Path], dev: str) -> dict:
    """1 枚の時間 [s]（480×480、推定を含む、そのまま入れる場合）。最初の 2 枚は除く。"""
    out: dict[str, float] = {}
    keys = {
        "nafnet": lambda y: run.m["nafnet"][0](y),
        "ddpm5": lambda y: run.dd.sample(run.m["ddpm"][0], y, 5, cd.gen(0)),
        "ddpm50": lambda y: run.dd.sample(run.m["ddpm"][0], y, 50, cd.gen(0)),
    }
    for k in ("unet_v2", "tcnaf_indep"):

        def pm(y, k=k):
            t_hat, n = run.estimate(y, "full")
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(torch.tensor([n], device=dev), ri.STEPS, ri.TAU)
            on = float(run.d.sigmas[t_hat]) >= nf.S0[k] * SCALE
            v = f"最後は外す（α={nf.ALPHAS[k]}）" if on else "RL-DC なし"
            return ri.restore(run.m[k][0], run.d, y, t_hat, s_tot, lam, v)[0]

        keys[k] = pm
    for k, fn in keys.items():
        ts = []
        for i, p in enumerate(paths):
            y = load_rgb(p, dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(y)
            torch.cuda.synchronize()
            if i >= 2:
                ts.append(time.perf_counter() - t0)
        out[k] = float(np.mean(ts))
        print(f"  時間 {k}: {out[k]:.3f} s", flush=True)
    return out


def report(test: dict | None, val: dict | None, smoke: bool) -> str:
    L = [
        "# 高解像度・カラーの検証（480×480、RGB、2026-11-29）",
        "",
        f"中央 {480 - 2 * BORDER}×{480 - 2 * BORDER} の RGB で PSNR [dB] / SSIM / LPIPS。学習は 256×256 の切り出しで 20 エポック。"
        "full = 480×480 をそのまま、tile = 256×256 の切り出しごと。",
        "",
    ]
    for name, res in (("テスト", test), ("val（学習の収束の確認）", val)):
        if not res:
            continue
        L += [f"## {name}", ""]
        sets = list(dict.fromkeys(r["set"] for r in res["rows"]))
        for s in sets:
            rs = [r for r in res["rows"] if r["set"] == s]
            L += [
                f"### {s}（{len(rs)} 枚）",
                "",
                "| 方法 | full | tile | 時間 [s] |",
                "|---|---|---|---|",
            ]
            for k, lab in METHODS.items():
                cells = []
                for mode in ("full", "tile"):
                    if f"{mode}|{k}" not in rs[0]["m"]:
                        cells.append("–")
                        continue
                    v = np.mean([r["m"][f"{mode}|{k}"] for r in rs], axis=0)
                    cells.append(f"{v[0]:.2f} / {v[1]:.4f} / {v[2]:.4f}")
                tt = res.get("time", {}).get(k)
                L.append(
                    f"| {lab} | {cells[0]} | {cells[1]} | {'–' if tt is None else f'{tt:.3f}'} |"
                )
            th = [r["info"]["full"]["t_hat"] for r in rs]
            L += ["", f"推定した t̂ の平均 {np.mean(th):.1f}（full）。", ""]
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--val", action="store_true", help="val も評価する")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    pt, pv = OUT / f"per_image{sfx}.json", OUT / f"per_image_val{sfx}.json"
    if not a.report:
        OUT.mkdir(parents=True, exist_ok=True)
        if a.val:
            pv.write_text(
                json.dumps(evaluate(VAL_SETS, a.smoke, "cuda"), ensure_ascii=False), "utf-8"
            )
        pt.write_text(json.dumps(evaluate(TEST_SETS, a.smoke, "cuda"), ensure_ascii=False), "utf-8")
    test = json.loads(pt.read_text("utf-8")) if pt.exists() else None
    val = json.loads(pv.read_text("utf-8")) if pv.exists() else None
    print(report(test, val, a.smoke))


if __name__ == "__main__":
    main()
