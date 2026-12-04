"""InDI・RDDM の零空間のハルシネーションの解析（査読対応、2026-12-04）。

表 9（experiments/2026-10-17_hallucination_map.py、表は paper/journal/tables/hallucination_null.csv）には
InDI と RDDM が入っていない。比較手法の一覧に InDI・RDDM を足したので、要旨・1 章・6.3 節の
「比較したどの手法よりも真の細部を多く再現する」を確かめるため、同じ集合・同じ定義で指標を出す。

- 復元: experiments/2026-11-27_review_baselines_eval.py と同じ重み・同じ関数（InDI は決定的、
  RDDM は画像ごとにシード 0 の generator）。5・50 ステップ。
- 指標: hallucination_map.py の analyze() と同じ（f_c、射影、added・missing・零空間／測定空間の RMS）。
  比較のため、既存の保存画像（runs/20261018_hallucination_outputs_trainsplit）の提案手法と
  条件付き DDPM 50 ステップも同じ関数で計算し直し、表 9 の値と一致することを確かめる。

実行（リポジトリのルート）:
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-04_null_indi_rddm.py --smoke
  DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-04_null_indi_rddm.py
出力: runs/20261204_null_indi_rddm{,_smoke}/<セット>/<方法>/*.png、
      results/null_indi_rddm/result{,_smoke}.json、results/null_indi_rddm_2026-12-04{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import load_image, to_uint8  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.seed import set_seed  # noqa: E402


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


hm = _mod("hallucination_map", "experiments/2026-10-17_hallucination_map.py")
be = _mod("review_baselines_eval", "experiments/2026-11-27_review_baselines_eval.py")
hc, tc = hm.hc, hm.tc

NEW = {
    "indi5": "InDI (5 steps)",
    "indi50": "InDI (50 steps)",
    "rddm5": "RDDM (5 steps)",
    "rddm50": "RDDM (50 steps)",
}
OLD = {  # 確認用（既存の保存画像）
    "nafnet": "NAFNet (direct)",
    "restormer": "Restormer (direct)",
    "ddpm5": "Cond. DDPM (5 steps)",
    "ddpm50": "Cond. DDPM (50 steps)",
    "unet_v2": "Proposed (TransUNet)",
    "tcnaf_indep": "Proposed (NAFNet)",
}
SEED1 = {
    "ddpm5": "ddpm5_seed1",
    "ddpm50": "ddpm50_seed1",
    "rddm5": "rddm5_seed1",
    "rddm50": "rddm50_seed1",
}
OLD_ROOT = ROOT / "runs/20261018_hallucination_outputs_trainsplit"


def out_root(smoke: bool) -> Path:
    return ROOT / ("runs/20261204_null_indi_rddm" + ("_smoke" if smoke else ""))


@torch.no_grad()
def generate(dev: str, smoke: bool) -> dict:
    indi, ck_i = be.load_run(be.RUNS["indi"], dev)
    rddm_net, ck_r = be.load_run(be.RUNS["rddm"], dev)
    rddm = be.RDDM(
        be.load_config(be.find_run(be.RUNS["rddm"]) / "config.yaml").diffusion.ddpm_timesteps, dev
    )
    g = lambda: be.cd.gen(0)  # noqa: E731
    fns = {
        "indi5": lambda y: be.indi_sample(indi, y, 5),
        "indi50": lambda y: be.indi_sample(indi, y, 50),
        "rddm5": lambda y: rddm.sample(rddm_net, y, 5, g()),
        "rddm50": lambda y: rddm.sample(rddm_net, y, 50, g()),
        # 乱数のシードによる変化（表 9 の Seed-dependent）を出すため、RDDM はシード 1 でも復元する
        "rddm5_seed1": lambda y: rddm.sample(rddm_net, y, 5, be.cd.gen(1)),
        "rddm50_seed1": lambda y: rddm.sample(rddm_net, y, 50, be.cd.gen(1)),
    }
    root = out_root(smoke)
    for sname, paths in hc.test_sets():
        for p in paths[: 3 if smoke else None]:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            for k, fn in fns.items():
                d = root / hm.set_dir(sname) / k
                d.mkdir(parents=True, exist_ok=True)
                img = to_uint8(fn(y)[0])
                Image.fromarray(np.asarray(img, dtype=np.uint8)).save(d / f"{p.stem}.png")
        print(f"  生成 {sname} 完了", flush=True)
    meta = {"indi": str(ck_i.relative_to(ROOT)), "rddm": str(ck_r.relative_to(ROOT))}
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def analyze(smoke: bool) -> dict:
    root = out_root(smoke)
    res: dict = {"sets": {}}
    for sname, paths in hc.test_sets():
        paths = paths[: 3 if smoke else None]
        gts = {p.stem: hm.to_f(load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))) for p in paths}
        fc = hm.cutoff(list(gts.values()), hm.NOISE[sname])
        meas = hm.FREQ <= fc
        null = ~meas
        rec: dict = {k: [] for k in {**OLD, **NEW}}
        for p in paths:
            gt = gts[p.stem]
            y = hm.to_f(Image.open(p).convert("L").resize((100, 100), Image.BILINEAR))
            x_tp = hm.tpi(y, meas)
            gn = hm.project(gt, null)
            for k in rec:
                base = OLD_ROOT if k in OLD else root
                x = hm.to_f(Image.open(base / hm.set_dir(sname) / k / f"{p.stem}.png"))
                xn = hm.project(x, null)
                gi, xi = hm.inner(gn).ravel(), hm.inner(xn).ravel()
                a = float(gi @ xi / (gi @ gi))
                rec[k].append(
                    {
                        "added": float(np.sum((xi - a * gi) ** 2) / (gi @ gi)),
                        "missing": (1 - a) ** 2,
                        "null_hm_rms": hm.rms(hm.null_hm(xn, gn)),
                        "meas_hm_rms": hm.rms(hm.project(x, meas) - x_tp),
                    }
                )
                s1 = SEED1.get(k)
                if s1 is not None:
                    x1 = hm.to_f(Image.open(base / hm.set_dir(sname) / s1 / f"{p.stem}.png"))
                    rec[k][-1]["seed_null_rms"] = hm.rms(
                        (xn - hm.project(x1, null)) / np.sqrt(2)
                    )
        res["sets"][sname] = {
            "cutoff": fc,
            "n": len(paths),
            "mean": {
                k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in rec.items()
            },
        }
        print(f"  解析 {sname} 完了（f_c = {fc:.3f}）", flush=True)
    return res


def report(res: dict, smoke: bool) -> str:
    sfx = "_smoke" if smoke else ""
    lines = [
        "# InDI・RDDM の零空間の解析（2026-12-04）",
        "",
        "スクリプト: experiments/2026-12-04_null_indi_rddm.py。定義は表 9（hallucination_map.py）と同じ。",
        "既存の手法の行は、表 9 の値と一致するかの確認のため同じ関数で計算し直したもの。",
        "",
    ]
    for sname, s in res["sets"].items():
        lines += [
            f"## {sname}（{s['n']} 枚、f_c = {s['cutoff']:.3f} 周期/画素）",
            "",
            "| 方法 | Added | Missing | Null-space HM | Measurement HM | Seed-dependent |",
            "|---|---|---|---|---|---|",
        ]
        for k, name in {**OLD, **NEW}.items():
            m = s["mean"][k]
            lines.append(
                f"| {name} | {m['added']:.3f} | {m['missing']:.3f} | "
                f"{m['null_hm_rms']:.2f} | {m['meas_hm_rms']:.2f} | "
                f"{m.get('seed_null_rms', 0.0):.2f} |"
            )
        lines.append("")
    text = "\n".join(lines)
    (ROOT / f"results/null_indi_rddm_2026-12-04{sfx}.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    a = ap.parse_args()
    set_seed(42, True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {} if a.skip_generate else generate(dev, a.smoke)
    res = analyze(a.smoke)
    res["meta"] = meta
    out = ROOT / "results/null_indi_rddm"
    out.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.smoke else ""
    (out / f"result{sfx}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(report(res, a.smoke))


if __name__ == "__main__":
    main()
