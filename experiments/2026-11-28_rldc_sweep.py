"""RL-DC が正解と無関係な成分を足さない設定を、検証用の画像（val）で調べ直す（2026-11-28、ユーザーの依頼）。

背景: §61 と experiments/2026-11-28_rldc_metrics.py で、RL-DC は正解に沿った中くらいの細部を増やすが、
正解と無関係な成分（描き足し・雑音）も増やすことが分かった。RL 法の反復回数 N、混ぜる割合 α、
逆過程の何ステップに RL-DC を入れるか（入れ方）を変えて、無関係な成分を増やさずに正解に沿った細部を戻す設定があるかを探す。
テスト画像（EDD2020）では選ばない（選んだ設定をテストで 1 回だけ確かめる）。

val（学習データ data/train_images の splits/val.txt。学習には使っていない）:
  学習の範囲: σ=1.5・1.75・2.0（雑音 0.02、derived/blind_val_*）、σ=2.0・雑音 0.05（derived/val_select_*）
  学習の外: ポアソン 1000・300、ポアソン 1000 ＋ガウス 0.02、ガウス 0.07、σ=3.0、円盤 半径 3、動きボケ 13 画素
    （derived/val_ood/<条件>/ に作る。作り方は §61 の EDD2020 の集合と同じ）
  各集合 20 枚。
設定（予測ネットワーク 2 つ。t̂・σ̂_n・λ は推定ネットワークから。RL-DC は全ての画像に入れ、閾値 s0 は後で σ̂ で分けて調べる）:
  α ∈ {0.05, 0.1, 0.2, 0.5} × N ∈ {2, 5, 10, 20} ×
  入れ方 ∈ {最初の 1 ステップ, 最初の 2 ステップ, 最後以外の全て（今の提案）, 全て}、
  ＋帯域制限（RL の補正に Wiener 型の重み、§20 の band、α 0.5・1.0、N=10、最後以外）、＋RL-DC なし（基準）。
指標: PSNR・LPIPS（中央 84×84）、帯域ごとの相関する成分・無関係な成分（中・高）、エッジの適合率・再現率（rldc_metrics と同じ）。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-11-28_rldc_sweep.py [--smoke] [--report]
出力: derived/val_ood/、results/rldc_sweep/per_image{,_smoke}.json、results/rldc_sweep_2026-11-28{,_smoke}.md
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import list_images, load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import QUANTIZATION_STD, carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1", "DEBLUR_TRAIN_SPLIT=1 で実行する（論文の重み）"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rm = _load("rldc_metrics", "2026-11-28_rldc_metrics.py")
bm = _load("blur_mismatch", "2026-10-04_blur_mismatch.py")
ood, jt, tc, ri, nf = rm.ood, rm.jt, rm.tc, rm.ri, rm.nf

VAL_OOD = ROOT / "derived/val_ood"
OUT = ROOT / "results/rldc_sweep"
REPORT = ROOT / "results/rldc_sweep_2026-11-28.md"
N_PER = 20
B = jt.BORDER
ALPHAS = (0.05, 0.1, 0.2, 0.5)
ITERS = (2, 5, 10, 20)
WHERE = {
    "first1": "最初の 1 ステップ",
    "first2": "最初の 2 ステップ",
    "skip_last": "最後以外の全て",
    "all": "全て",
}
IN_RANGE = {
    "σ=1.5": ROOT / "derived/blind_val_sigma1.5_noise0.02",
    "σ=1.75": ROOT / "derived/blind_val_sigma1.75_noise0.02",
    "σ=2.0": ROOT / "derived/blind_val_sigma2.0_noise0.02",
    "σ=2.0・雑音 0.05": ROOT / "derived/val_select_sigma2.0_noise0.05",
}
OOD_CONDS = ("poisson1000", "poisson300", "mixed", "gauss0.07", "gauss3.0", "disk3", "motion13")


def settings() -> dict[str, tuple]:
    """名前 → (入れ方, α, N, 帯域制限か)。"""
    s: dict[str, tuple] = {"none": ("none", 0.0, 0, False)}
    for w in WHERE:
        for a in ALPHAS:
            for n in ITERS:
                s[f"{w}|a{a}|n{n}"] = (w, a, n, False)
    for a in (0.5, 1.0):
        s[f"band|a{a}|n10"] = ("skip_last", a, 10, True)
    return s


def val_stems() -> list[str]:
    return [p.stem for p in list_images(IN_RANGE["σ=2.0"])][:N_PER]


def make_val_ood(cond: str) -> list[Path]:
    """val の正解から、§61 と同じ作り方で学習の外の劣化画像を作る（無ければ）。"""
    out = VAL_OOD / cond
    stems = val_stems()
    if not (out / "README.txt").exists():
        out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            x = load_image(tc.VAL_GT / f"{stem}.jpg", 100).unsqueeze(0)
            g = torch.Generator().manual_seed(zlib.crc32(f"val_ood/{cond}/{stem}".encode()))
            if cond in ("poisson1000", "poisson300", "mixed"):
                b01 = ((ood.gauss_blur(x, 2.0) + 1) / 2).clamp(0, 1)
                peak = 300.0 if cond == "poisson300" else 1000.0
                y = torch.poisson(b01 * peak, generator=g) / peak * 2 - 1
                if cond == "mixed":
                    y = y + torch.randn(y.shape, generator=g) * 0.02
            else:
                if cond == "gauss0.07":
                    y, noise = ood.gauss_blur(x, 2.0), 0.07
                elif cond == "gauss3.0":
                    y, noise = ood.gauss_blur(x, 3.0), 0.02
                else:
                    if cond == "disk3":
                        k = ood.disk_kernel(3.0)
                    else:
                        rng = np.random.default_rng(
                            zlib.crc32(f"val_ood/{cond}/{stem}/theta".encode())
                        )
                        k = bm.motion_kernel(13.0, float(rng.uniform(0, math.pi)))
                    kt = torch.from_numpy(k).float()[None, None]
                    p = kt.shape[-1] // 2
                    y, noise = F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), kt), 0.02
                y = y + torch.randn(y.shape, generator=g) * noise
            Image.fromarray(to_uint8(y[0]), mode="L").save(out / f"{stem}.png", format="PNG")
        (out / "README.txt").write_text(
            f"条件 {cond}、val の {len(stems)} 枚（正解は data/train_images）。"
            "experiments/2026-11-28_rldc_sweep.py で作成。\n",
            encoding="utf-8",
        )
    return [out / f"{s}.png" for s in stems]


def val_sets() -> list[tuple[str, str, list[Path]]]:
    """(グループ, 名前, 画像)。"""
    sets = [("学習の範囲", k, list_images(v)[:N_PER]) for k, v in IN_RANGE.items()]
    sets += [("学習の外", c, make_val_ood(c)) for c in OOD_CONDS]
    return sets


@torch.no_grad()
def restore(
    model, d, y, t_hat: int, s_tot: float, carry, where: str, alpha: float, n: int, band: bool
):
    """5 ステップの逆過程（ri.restore と同じ更新式）に、指定の入れ方・α・N の RL-DC を入れる。"""
    steps = d.step_schedule(d.num_timesteps, ri.STEPS, t_hat)
    x = y
    for k, t_idx in enumerate(steps):
        last = k == len(steps) - 1
        t = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=x.device)
        x0 = model(x, t)
        s = torch.quantile(x0.abs().view(x0.shape[0], -1), 0.99, dim=1, keepdim=True)[0]
        s = torch.clamp(s, min=1.0).view(-1, 1, 1, 1)
        x0 = torch.clamp(x0, -s, s) / s
        on = {
            "none": False,
            "first1": k == 0,
            "first2": k < 2,
            "skip_last": not last,
            "all": True,
        }[where]
        if on:
            if band:
                rl = d.apply_richardson_lucy(x0, y, n, 1.0, psf_t=t_hat)
                x0 = x0 + alpha * ri.band_limit(d, x0, rl - x0, t_hat, s_tot)
            else:
                x0 = d.apply_richardson_lucy(x0, y, n, alpha, psf_t=t_hat)
        if last:
            return x0
        t_next = torch.full_like(t, steps[k + 1])
        x = d.blur(x0, t_next) + carry * (x - d.blur(x0, t))
    return x


@torch.no_grad()
def evaluate(smoke: bool) -> list[dict]:
    dev = "cuda"
    run = jt.Runner(dev)
    r = run.r
    sc = tc.Scorer(dev)
    c = slice(B, -B)
    sets = settings()
    if smoke:
        sets = {
            k: v for k, v in sets.items() if k in ("none", "skip_last|a0.1|n10", "band|a0.5|n10")
        }
    rows = []
    for group, name, paths in val_sets():
        for p in paths[: 2 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.VAL_GT / f"{p.stem}.jpg", (100, 100)).astype(np.float64)
            t_hat, n_hat = r.est.estimate(y, tc.T)
            t_hat, n = int(t_hat[0]), float(n_hat[0])
            s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
            lam = carry_from_noise(n_hat.view(-1), ri.STEPS, ri.TAU)
            m = {}
            for k in jt.PRED:
                model = r.models[k][0]
                for sk, prm in sets.items():
                    u8 = to_uint8(restore(model, r.d, y, t_hat, s_tot, lam, *prm)[0])
                    img = u8.astype(np.float64)
                    sc.acc.clear()
                    sc.add("x", gt[c, c].astype(np.uint8), u8[c, c])
                    e = rm.edges(img[c, c], gt[c, c])
                    m[f"{k}|{sk}"] = {
                        "psnr": sc.acc["x"][0][0],
                        "lpips": sc.acc["x"][2][0],
                        **rm.band_stats(img, gt),
                        "edge_p": e["edge_p"],
                        "edge_r": e["edge_r"],
                    }
            rows.append(
                {
                    "group": group,
                    "set": name,
                    "stem": p.stem,
                    "sigma_hat": float(r.d.sigmas[t_hat]),
                    "m": m,
                }
            )
        print(f"  {name} 完了", flush=True)
    return rows


KEYS = ("psnr", "lpips", "corr_mid", "unc_mid", "corr_high", "unc_high", "edge_p", "edge_r")


def summarize(rows: list[dict], k: str, sk: str, group: str | None, s0: float = 0.0) -> dict:
    """設定 sk − RL-DC なし の平均（σ̂ < s0 の画像は RL-DC なしとして扱う）。"""
    rs = [r for r in rows if (group is None or r["group"] == group)]
    out = {}
    for mk in KEYS:
        d = [
            (r["m"][f"{k}|{sk}"][mk] if r["sigma_hat"] >= s0 else r["m"][f"{k}|none"][mk])
            - r["m"][f"{k}|none"][mk]
            for r in rs
        ]
        out[mk] = float(np.mean(d))
    return out


def report(rows: list[dict], smoke: bool) -> str:
    sks = list(next(iter(rows))["m"].keys())
    sks = list(dict.fromkeys(s.split("|", 1)[1] for s in sks))
    L = [
        "# RL-DC の設定の調べ直し（val、2026-11-28）",
        "",
        "値は RL-DC なし（適応 λ だけ）との差の平均。無関係な成分（中・高）は小さいほど良く、相関する成分・エッジ・PSNR は大きいほど、LPIPS は小さいほど良い。",
        "「無関係を増やさない」= 学習の範囲と学習の外の両方で、無関係な成分（中・高）の差が 0 以下。",
        "",
    ]
    for k in jt.PRED:
        L += [f"## {jt.PRED[k]}", ""]
        for group in ("学習の範囲", "学習の外"):
            L += [
                f"### {group}",
                "",
                "| 設定 | PSNR | LPIPS | 相関（中） | 無関係（中） | 相関（高） | 無関係（高） | エッジ適合率 | エッジ再現率 |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            res = {sk: summarize(rows, k, sk, group) for sk in sks if sk != "none"}
            order = sorted(res, key=lambda s: res[s]["lpips"])
            for sk in order:
                v = res[sk]
                L.append(
                    f"| {sk} | {v['psnr']:+.3f} | {v['lpips']:+.4f} | {v['corr_mid']:+.4f} | {v['unc_mid']:+.4f} | "
                    f"{v['corr_high']:+.4f} | {v['unc_high']:+.4f} | {v['edge_p']:+.4f} | {v['edge_r']:+.4f} |"
                )
            L.append("")
        ok = []
        for sk in sks:
            if sk == "none":
                continue
            a, b = summarize(rows, k, sk, "学習の範囲"), summarize(rows, k, sk, "学習の外")
            if max(a["unc_mid"], a["unc_high"], b["unc_mid"], b["unc_high"]) <= 0:
                ok.append((sk, a, b))
        L += [f"### 無関係な成分を増やさない設定（{len(ok)} 個、学習の外の LPIPS の順）", ""]
        L += [
            "| 設定 | 範囲: LPIPS / 相関（中） | 外: LPIPS / 相関（中） / PSNR |",
            "|---|---|---|",
        ]
        for sk, a, b in sorted(ok, key=lambda x: x[2]["lpips"])[:15]:
            L.append(
                f"| {sk} | {a['lpips']:+.4f} / {a['corr_mid']:+.4f} | {b['lpips']:+.4f} / {b['corr_mid']:+.4f} / {b['psnr']:+.3f} |"
            )
        L.append("")
    text = "\n".join(L) + "\n"
    REPORT.with_name(REPORT.stem + ("_smoke" if smoke else "") + ".md").write_text(text, "utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    path = OUT / f"per_image{sfx}.json"
    if a.report:
        rows = json.loads(path.read_text("utf-8"))
    else:
        rows = evaluate(a.smoke)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    print(report(rows, a.smoke)[:3000])


if __name__ == "__main__":
    main()
