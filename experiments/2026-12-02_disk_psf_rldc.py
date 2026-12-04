"""焦点ずれの円板の PSF を、使う時点で分かっているものとして RL-DC に与える（2026-12-02、研究メモ §98、ユーザーの依頼）。

§94 で、ガウシアンで学習した提案手法は円板の PSF（幾何光学の焦点ずれのモデル）でも LPIPS が最良だったが、直接回帰との PSNR の差が
ガウシアンの 0.3〜0.8 dB から 0.7〜1.5 dB に広がった。「学習のときには分からないが、使うときにはレンズの PSF が分かる」場合を想定し、
RL-DC の PSF を推定した等方ガウシアンから真の円板に差し替えて、学習し直さずにこの差が縮まるかを見る。
集合: derived/realistic_blur の円板 R = 2・3・4 画素（σ = 1.0・1.5・2.0 相当、EDD2020 の 97 枚、雑音 0.02）。比べるためガウシアン σ = 1.0・1.5・2.0 も。
方法: 提案手法（時刻条件付き NAFNet・改良 TransUNet、推定した開始時刻・λ）で、RL-DC なし / 推定ガウシアンの PSF / 真の PSF。
      α ∈ {0.1, 0.5}、反復 N ∈ {10, 50}、最後以外の全てのステップ（σ̂ による切り替えはしない）。表 2a と同じ重み。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-02_disk_psf_rldc.py [--smoke]
出力: results/disk_psf_rldc/result{,_smoke}.json、results/disk_psf_rldc_2026-12-02{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.noise import carry_from_noise  # noqa: E402

assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _load("rb2", "2026-12-01_realistic_blur.py")
wu = _load("wu", "2026-11-28_rldc_when_useful.py")
jt, tc, ri = rb.jt, rb.tc, rb.jt.ri

OUT = ROOT / "results/disk_psf_rldc"
REPORT = ROOT / "results/disk_psf_rldc_2026-12-02.md"
SETS = {f"ガウシアン σ={s}": ("gauss", s) for s in (1.0, 1.5, 2.0)} | {
    f"円板 R={2 * s:g}（σ={s} 相当）": ("disk", s) for s in (1.0, 1.5, 2.0)
}
CFGS = [(a, n) for a in (0.1, 0.5) for n in (10, 50)]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = jt.Runner("cuda")
    sc = tc.Scorer("cuda")
    c = slice(jt.BORDER, -jt.BORDER)
    res: dict = {}
    for name, (kind, s) in SETS.items():
        true_k = rb.kernel(kind, s).cuda()
        for k in jt.PRED:
            model = run.r.models[k][0]
            sc.acc.clear()
            for p in sorted(rb.set_dir(name).glob("*.png"))[: 3 if a.smoke else None]:
                y = load_image(p, 100).unsqueeze(0).to("cuda")
                gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
                t_hat, n_hat = run.r.est.estimate(y, tc.T)
                t_hat, n = int(t_hat[0]), float(n_hat[0])
                lam = carry_from_noise(torch.tensor([n], device="cuda"), ri.STEPS, ri.TAU)
                outs = {"RL-DC なし": wu.restore(model, run.r.d, y, t_hat, lam, 0.0, None)}
                for al, nn in CFGS:
                    wu.N_RL = nn
                    outs[f"推定ガウシアン α={al} N={nn}"] = wu.restore(
                        model, run.r.d, y, t_hat, lam, al, None
                    )
                    outs[f"真の PSF α={al} N={nn}"] = wu.restore(
                        model, run.r.d, y, t_hat, lam, al, true_k
                    )
                wu.N_RL = 10
                outs["提案手法（論文の設定）"] = run.final(k, y, t_hat, n)
                for v, img in outs.items():
                    sc.add(
                        v,
                        gt[c, c],
                        ((img[0, 0].clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()[c, c],
                    )
            res[f"{name}|{k}"] = sc.means()
            print(f"  {name}・{k} 完了", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (OUT / f"result{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    keys = ["提案手法（論文の設定）", "RL-DC なし"] + [
        f"{w} α={al} N={nn}" for al, nn in CFGS for w in ("推定ガウシアン", "真の PSF")
    ]
    L = [
        "# 焦点ずれの円板の PSF を RL-DC に与える（2026-12-02、§98）",
        "",
        "EDD2020 の 97 枚、100×100 のグレー、雑音 0.02。PSNR [dB] / LPIPS（中央 84×84）。直接回帰（Restormer）の値は results/realistic_blur_2026-12-01.md。",
        "",
    ]
    for k in jt.PRED:
        L += [
            f"## {jt.PRED[k]}",
            "",
            "| 集合 | " + " | ".join(keys) + " |",
            "|---|" + "---|" * len(keys),
        ]
        for name in SETS:
            m = res[f"{name}|{k}"]
            L.append(
                f"| {name} | " + " | ".join(f"{m[v][0]:.2f} / {m[v][2]:.4f}" for v in keys) + " |"
            )
        L.append("")
    text = "\n".join(L)
    REPORT.with_name(REPORT.stem + sfx + ".md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
