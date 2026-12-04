"""条件付き DDPM（比較手法）の評価（2026-10-16）。

重み: configs/cond_ddpm_nafnet.yaml で学習した run の EMA の重み（checkpoints/ema_last.pt）。
推論: DDIM（η=0）で S ∈ {5, 10, 20, 50} ステップ。初期値 x_T の乱数は画像ごとに固定（シード 0）。
評価: 提案手法と同じ val（tc_eval の 160 枚）とテスト（EDD2020 386 枚、雑音 0〜0.05 の 97 枚、ボケの強さ 6 段階、
  学習に無いボケ）に、雑音 0.04・0.07・0.1 の 97 枚（experiments/2026-10-16_noise_final.py と同じ）を加える。
  さらに EDD2020 386 枚で、乱数のシードを 3 通りに変えたときの画素ごとの標準偏差（[0,255]）を測る
  （同じ入力から違う画像が出る程度。提案手法は決定的なので 0）。
処理時間は EDD2020 の先頭 50 枚で、1 枚ずつ測る（最初の 5 枚は除く）。

実行:
  python experiments/2026-10-16_cond_ddpm_eval.py           （約 1 時間）
  python experiments/2026-10-16_cond_ddpm_eval.py --smoke --run runs/<id>   （各セット 2 枚）
  python experiments/2026-10-16_cond_ddpm_eval.py --report
出力: results/cond_ddpm/result.json、results/cond_ddpm_2026-10-16.md、paper/journal/tables/cond_ddpm.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.config import load_config  # noqa: E402
from deblur.data import load_image, read_file_list, to_uint8  # noqa: E402
from deblur.ddpm import ConditionalDDPM  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tc_eval", ROOT / "experiments/2026-10-08_tc_eval.py"
)
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

OUT = ROOT / "results/cond_ddpm/result.json"
REPORT = ROOT / "results/cond_ddpm_2026-10-16.md"
CSV = ROOT / "paper/journal/tables/cond_ddpm.csv"
STEPS = (5, 10, 20, 50)
SEEDS = (0, 1, 2)
EXTRA_NOISES = ("0.04", "0.07", "0.1")


def find_run() -> Path:
    name = tc.split_name("cond_ddpm_nafnet")  # 学習し直した重み（DEBLUR_TRAIN_SPLIT=1、研究メモ §37）
    runs = [
        p
        for p in sorted(ROOT.glob(f"runs/*_{name}"))
        if p.name.split("_", 1)[1] == name and (p / "checkpoints/ema_last.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError("学習が終わった cond_ddpm_nafnet の run がない")
    return runs[-1]


def test_sets() -> list[tuple[str, list[Path], float | None]]:
    sets = tc.test_sets()
    for n in EXTRA_NOISES:
        files = read_file_list(
            ROOT / f"derived/edd_sigma2.0_noise{n}", ROOT / "splits/edd_sweep.txt"
        )
        sets.append((f"ノイズ {n}", files, 2.0))
    return sets


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@torch.no_grad()
def run_sets(model, dd, sets, gt_dir: Path, dev: str, per_set: int | None) -> dict:
    """{セット: {S: [PSNR, SSIM, LPIPS, 枚数]}}"""
    sc = tc.Scorer(dev)
    for name, paths, _ in sets:
        for p in paths[:per_set] if per_set else paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(gt_dir / f"{p.stem}.jpg", (100, 100))
            for s in STEPS:
                sc.add((name, s), gt, to_uint8(dd.sample(model, y, s, gen(0))[0]))
        print(f"  {name} 完了", flush=True)
    out: dict = {}
    for (name, s), v in sc.means().items():
        out.setdefault(name, {})[str(s)] = v
    return out


@torch.no_grad()
def seed_spread(model, dd, paths: list[Path], dev: str) -> dict:
    """シードを変えたときの画素ごとの標準偏差（[0,255]）の画像平均と、シードごとの PSNR の差。"""
    sc = tc.Scorer(dev)
    out = {}
    for s in STEPS:
        stds, ranges = [], []
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(tc.EDD_GT / f"{p.stem}.jpg", (100, 100))
            imgs = [to_uint8(dd.sample(model, y, s, gen(k))[0]) for k in SEEDS]
            stack = np.stack([np.asarray(im, dtype=np.float64) for im in imgs])
            stds.append(float(stack.std(axis=0).mean()))
            sc.acc.clear()
            for im in imgs:
                sc.add("x", gt, im)
            ps = sc.acc["x"][0]
            ranges.append(max(ps) - min(ps))
        out[str(s)] = {"pixel_std": float(np.mean(stds)), "psnr_range": float(np.mean(ranges))}
        print(f"  シードのばらつき S={s} 完了", flush=True)
    return out


@torch.no_grad()
def timing(model, dd, paths: list[Path], dev: str) -> dict:
    out = {}
    for s in STEPS:
        ts = []
        for i, p in enumerate(paths[:50]):
            y = load_image(p, 100).unsqueeze(0).to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dd.sample(model, y, s, gen(0))
            torch.cuda.synchronize()
            if i >= 5:
                ts.append(time.perf_counter() - t0)
        out[str(s)] = float(np.mean(ts))
    return out


def evaluate(dev: str, smoke: bool, run: Path | None = None) -> dict:
    run = run or find_run()
    cfg = load_config(run / "config.yaml")
    model = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    model.load_state_dict(
        torch.load(run / "checkpoints/ema_last.pt", map_location=dev, weights_only=True)
    )
    dc = cfg.diffusion
    dd = ConditionalDDPM(dc.ddpm_timesteps, dc.ddpm_beta_start, dc.ddpm_beta_end, dev)
    per = 2 if smoke else None
    print("val", flush=True)
    val = run_sets(model, dd, tc.val_sets(), tc.VAL_GT, dev, per or tc.VAL_PER_SET)
    print("test", flush=True)
    sets = test_sets()
    test = run_sets(model, dd, sets, tc.EDD_GT, dev, per)
    edd = sets[0][1][: (2 if smoke else None)]
    spread = seed_spread(model, dd, edd, dev)
    times = timing(model, dd, sets[0][1][: (8 if smoke else 50)], dev)
    return {
        "run": run.name,
        "weights": "checkpoints/ema_last.pt",
        "val": val,
        "test": test,
        "seed_spread": spread,
        "time": times,
    }


def report() -> None:
    r = json.loads(OUT.read_text(encoding="utf-8"))
    L = [
        "# 条件付き DDPM（比較手法）の評価（2026-10-16）",
        "",
        f"スクリプト: `experiments/2026-10-16_cond_ddpm_eval.py`。重み: `{r['run']}/{r['weights']}`（EMA）。"
        "時刻条件付き NAFNet と同じ構成で ε を予測、DDIM（η=0）、初期値の乱数はシード 0。",
        "",
        "## val 全体（160 枚の平均、PSNR / SSIM / LPIPS）",
        "",
        "| S | PSNR | SSIM | LPIPS |",
        "|---|---|---|---|",
    ]
    for s in map(str, STEPS):
        v = np.average(
            [r["val"][k][s][:3] for k in r["val"]],
            axis=0,
            weights=[r["val"][k][s][3] for k in r["val"]],
        )
        L.append(f"| {s} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} |")
    L += ["", "## テスト（PSNR / SSIM / LPIPS）", ""]
    L += ["| テスト | " + " | ".join(f"S={s}" for s in STEPS) + " |"]
    L += ["|---|" + "---|" * len(STEPS)]
    for name, by in r["test"].items():
        cells = [f"{by[str(s)][0]:.2f} / {by[str(s)][1]:.4f} / {by[str(s)][2]:.4f}" for s in STEPS]
        L.append(f"| {name}（{by[str(STEPS[0])][3]} 枚） | " + " | ".join(cells) + " |")
    L += ["", "## 乱数のシード（3 通り）による違い（EDD2020 386 枚）と処理時間", ""]
    L += ["| S | 画素ごとの標準偏差 [0–255] | PSNR の最大−最小 [dB] | 1 枚の時間 [s] |"]
    L += ["|---|---|---|---|"]
    for s in map(str, STEPS):
        sp = r["seed_spread"][s]
        L.append(f"| {s} | {sp['pixel_std']:.2f} | {sp['psnr_range']:.2f} | {r['time'][s]:.3f} |")
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("✅", REPORT)
    rows = ["test,steps,psnr,ssim,lpips,n,pixel_std_seed,time_s"]
    for name, by in r["test"].items():
        for s in map(str, STEPS):
            p, ss, lp, n = by[s]
            extra = (
                f"{r['seed_spread'][s]['pixel_std']:.2f},{r['time'][s]:.3f}"
                if name == "EDD2020 386 枚"
                else ","
            )
            rows.append(f"{name},{s},{p:.2f},{ss:.4f},{lp:.4f},{n},{extra}")
    CSV.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("✅", CSV)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--run", type=Path, help="評価する run（省略時は学習が終わった最新の run）")
    a = ap.parse_args()
    if a.report:
        report()
        return
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    res = evaluate(dev, a.smoke, a.run)
    out = OUT.with_name("result_smoke.json") if a.smoke else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("✅", out)


if __name__ == "__main__":
    main()
