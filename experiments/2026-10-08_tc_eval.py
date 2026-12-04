"""案 2・3（TransUNet と時刻条件付き NAFNet）と、構成要素の寄与の分析の評価（2026-10-08）。

学習: experiments/2026-10-08_tc_training.sh。モデルごとに結果を results/tc_eval/<キー>.json に保存し、
--report で全ての結果を results/tc_eval_2026-10-08.md にまとめる（学習が終わったモデルから順に評価できる）。

Cold Diffusion のモデル（予測ネットワーク）は、次の組み合わせを val で比べて PSNR で設定を選び、テストする:
  - ボケの強さ（開始時刻 t̂ と RL-DC の PSF）: "E3-3"（従来の推定、ネットワーク 3 回）/ "推定NW"（案 3）/ "真値"（val のみ、上限の確認）
  - 更新式の λ: "1"（元の Cold Diffusion）/ "MAD"（適応 λ、雑音を MAD で推定）/ "推定NW"（適応 λ、雑音を案 3 で推定）。τ=0.001
  - RL-DC: α=0（なし）/ 0.5（N=10）
  - ステップ数: 5（従来）/ 1（t̂ で x̂0 を 1 回予測するだけ）
val: 学習画像から選んだ画像（ボケ σ=0.75〜2.0・ノイズ 0.02、σ=2.0 でノイズ 0 と 0.05）の各先頭 20 枚、計 160 枚
（TransUNet は 1 枚あたりの時間が長く、全 440 枚では学習と並行して数時間かかるため）。
注意: 比較手法と同じく全 4,683 枚で学習しているので、val の画像は学習に含まれる（設定の選択にだけ使う）。
テスト: EDD2020（386 枚、ノイズ強度 97 枚 × 5、ボケの強さ 40 枚 × 6、学習にないボケ 40 枚 × 6）。

直接回帰のモデル（NAFNet・Restormer・構成要素を入れ替えた NAFNet）はテストだけ。

実行:
  python experiments/2026-10-08_tc_eval.py --model <キー>   （キーは MODELS）
  python experiments/2026-10-08_tc_eval.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.blur_estimate import estimate_start_t, predict_clipped  # noqa: E402
from deblur.config import load_config  # noqa: E402
from deblur.data import list_images, load_image, read_file_list, to_uint8  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402
from deblur.evaluate import load_gray  # noqa: E402
from deblur.metrics import LPIPSMetric, psnr, ssim  # noqa: E402
from deblur.models import Unet, build_model, task_of  # noqa: E402
from deblur.noise import carry_from_noise, estimate_noise_std  # noqa: E402
from deblur.seed import set_seed  # noqa: E402

OUT_DIR = ROOT / "results/tc_eval"
REPORT = ROOT / "results/tc_eval_2026-10-08.md"
EDD_GT = ROOT / "data/EDD2020/originalImages"
VAL_GT = Path("data/train_images")
T = 50
STEPS = 5
TAU = 0.001
RL_N = 10
VAL_PER_SET = 20

# キー → (表示名, run の name（None なら元の重み）)
MODELS: dict[str, tuple[str, str | None]] = {
    "unet_orig": ("TransUNet（元の重み、雑音 ∝ t）", None),
    "unet_indep": ("TransUNet＋独立ノイズ（案 2）", "cold_unet_indep"),
    "unet_v2": ("改良 TransUNet（u6 の構造）＋独立ノイズ", "cold_unet_v2"),
    "tcnaf_indep": ("時刻条件付き NAFNet＋独立ノイズ（案 1＋2）", "cold_nafnet_indep"),
    "tcnaf_scaled": ("時刻条件付き NAFNet、雑音 ∝ t", "cold_nafnet_scaled"),
    "tcnaf_coldopt": ("時刻条件付き NAFNet＋独立ノイズ、元の最適化", "cold_nafnet_indep_coldopt"),
    "nafnet": ("NAFNet（直接回帰）", "nafnet_indep"),
    "restormer": ("Restormer（直接回帰）", "restormer_indep"),
    "abl_none": ("NAFNet − SCA", "nafnet_abl_none"),
    "abl_gelu": ("NAFNet、SimpleGate → GELU", "nafnet_abl_gelu"),
    "abl_mdta": ("NAFNet、SCA → MDTA", "nafnet_abl_mdta"),
    "abl_gdfn": ("NAFNet、FFN → GDFN", "nafnet_abl_gdfn"),
    "abl_balanced": ("NAFNet、ブロックを各解像度に分ける", "nafnet_abl_balanced"),
}


# 検証用（splits/val.txt の 468 枚）を除いた 4,215 枚で学習し直した重みを使うか（研究メモ §37）。
# 環境変数 DEBLUR_TRAIN_SPLIT=1 のとき、下の run は name に "_trainsplit" を付けた run を使う（configs/*_trainsplit.yaml）。
TRAIN_SPLIT = os.environ.get("DEBLUR_TRAIN_SPLIT", "0") == "1"
RETRAINED = {
    "cold_unet_v2",
    "cold_nafnet_indep",
    "estimator",
    "nafnet_indep",
    "restormer_indep",
    "cond_ddpm_nafnet",
}


def split_name(name: str) -> str:
    """TRAIN_SPLIT のとき、学習し直した run の name を返す。"""
    return f"{name}_trainsplit" if TRAIN_SPLIT and name in RETRAINED else name


def find_run(name: str) -> Path:
    """name の学習が最後まで終わった run（最新）を返す。"""
    name = split_name(name)
    runs = [
        p
        for p in sorted(ROOT.glob(f"runs/*_{name}"))
        if p.name.split("_", 1)[1] == name and (p / "checkpoints/last.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError(f"学習が終わった run がない: {name}")
    return runs[-1]


def load_model(key: str, dev: str) -> tuple[torch.nn.Module, str, str]:
    """(モデル, 学習の種類, 出典) を返す。"""
    run_name = MODELS[key][1]
    if run_name is None:
        m = Unet().to(dev).eval()
        ckpt = ROOT / "checkpoints_transu-net/checkpoint_50.pt"
        m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        return m, "diffusion", str(ckpt.relative_to(ROOT))
    run = find_run(run_name)
    cfg = load_config(run / "config.yaml")
    m = build_model(cfg.model.arch, cfg.data.in_channels, cfg.model.kwargs).to(dev).eval()
    m.load_state_dict(torch.load(run / "checkpoints/last.pt", map_location=dev, weights_only=True))
    return m, task_of(cfg.model.arch), run.name


def sigma_to_t(d: BlurringDiffusion, sigma: float) -> int:
    return int(torch.argmin((d.sigmas - sigma).abs()).item())


def val_sets() -> list[tuple[str, list[Path], float]]:
    """(名前, 画像, 真のボケ σ)。"""
    sets = []
    for s in ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0"):
        sets.append(
            (f"σ={s}", list_images(ROOT / f"derived/blind_val_sigma{s}_noise0.02"), float(s))
        )
    for n in ("0.0", "0.05"):
        sets.append(
            (f"σ=2.0・ノイズ {n}", list_images(ROOT / f"derived/val_select_sigma2.0_noise{n}"), 2.0)
        )
    return sets


def test_sets() -> list[tuple[str, list[Path], float | None]]:
    tests: list[tuple[str, list[Path], float | None]] = [
        (
            "EDD2020 386 枚",
            list_images(ROOT / "data/synthetic_blurry_dataset/sigma_2.0_EDD_noisy"),
            2.0,
        )
    ]
    for n in ("0.0", "0.01", "0.02", "0.03", "0.05"):
        files = read_file_list(
            ROOT / f"derived/edd_sigma2.0_noise{n}", ROOT / "splits/edd_sweep.txt"
        )
        tests.append((f"ノイズ {n}", files, 2.0))
    for s in ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0"):
        tests.append(
            (f"ボケ σ={s}", list_images(ROOT / f"derived/blind_edd_sigma{s}_noise0.02"), float(s))
        )
    for c in ("iso1.5", "aniso2.0_0.75", "aniso1.5_1.0", "motion5", "motion9", "motion13"):
        tests.append(
            (f"学習にないボケ {c}", list_images(ROOT / f"derived/blur_mismatch/{c}"), None)
        )
    return tests


class Restorer:
    """Cold Diffusion のモデルで、設定ごとに 1 枚を復元する（推定の結果は画像ごとに使い回す）。"""

    def __init__(self, model, est, d: BlurringDiffusion) -> None:
        self.model, self.est, self.d = model, est, d

    def prepare(self, y: torch.Tensor, true_sigma: float | None, need_e33: bool) -> dict:
        t_nw, n_nw = self.est.estimate(y, T)
        info = {"t_推定NW": int(t_nw[0]), "n_推定NW": n_nw.view(-1), "n_MAD": estimate_noise_std(y)}
        if need_e33:
            info["t_E3-3"] = estimate_start_t(self.model, self.d, y)
        if true_sigma is not None:
            info["t_真値"] = sigma_to_t(self.d, true_sigma)
        return info

    def run(self, y: torch.Tensor, info: dict, est: str, lam: str, alpha: float, steps: int):
        t_hat = info[f"t_{est}"]
        if steps == 1:
            x = predict_clipped(self.model, y, t_hat)
            if alpha > 0:
                x = self.d.apply_richardson_lucy(x, y, RL_N, alpha, psf_t=t_hat)
            return x
        carry = 1.0 if lam == "1" else carry_from_noise(info[f"n_{lam}"], STEPS, TAU)
        return self.d.restore(
            self.model, y, alpha, RL_N, num_steps=steps, carry=carry, start_t=t_hat
        )


def setting_name(est: str, lam: str, alpha: float, steps: int) -> str:
    if steps == 1:
        return f"1 回予測・t̂ {est}・α={alpha}"
    return f"{steps} ステップ・t̂ {est}・λ {lam}・α={alpha}"


def val_settings() -> list[tuple[str, str, float, int]]:
    out = []
    for est in ("E3-3", "推定NW", "真値"):
        for lam in ("1", "MAD", "推定NW"):
            for alpha in (0.0, 0.5):
                out.append((est, lam, alpha, STEPS))
    for est in ("推定NW", "真値"):
        for alpha in (0.0, 0.5):
            out.append((est, "-", alpha, 1))
    return out


class Scorer:
    def __init__(self, dev: str, border: int = 0) -> None:
        """border: 評価で除く端の画素数（0 なら全体。研究メモ §35）。"""
        self.lp = LPIPSMetric(dev)
        self.acc: dict = {}
        self.border = border

    def add(self, key, gt, img) -> None:
        if self.border:
            c = slice(self.border, -self.border)
            gt, img = gt[c, c], img[c, c]
        a = self.acc.setdefault(key, [[], [], []])
        a[0].append(psnr(gt, img))
        a[1].append(ssim(gt, img))
        a[2].append(self.lp(gt, img))

    def means(self) -> dict:
        return {
            k: [float(np.mean(v[0])), float(np.mean(v[1])), float(np.mean(v[2])), len(v[0])]
            for k, v in self.acc.items()
        }


def evaluate_diffusion(key: str, model, est, dev: str, src: str) -> dict:
    d = BlurringDiffusion(0.02, 2.0, T, device=dev)
    r = Restorer(model, est, d)
    settings = val_settings()
    # 1) val
    sc = Scorer(dev)
    est_err: dict[str, list[float]] = {"E3-3": [], "推定NW": []}
    noise_err: dict[str, list[float]] = {"MAD": [], "推定NW": []}
    for sname, paths, true_sigma in val_sets():
        paths = paths[:VAL_PER_SET]
        true_noise = 0.0 if "ノイズ 0.0" in sname else 0.05 if "ノイズ 0.05" in sname else 0.02
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(VAL_GT / f"{p.stem}.jpg", (100, 100))
            info = r.prepare(y, true_sigma, need_e33=True)
            for e in est_err:
                est_err[e].append(abs(float(d.sigmas[info[f"t_{e}"]]) - true_sigma))
            for e in noise_err:
                noise_err[e].append(abs(float(info[f"n_{e}"][0]) - true_noise))
            for s in settings:
                x = r.run(y, info, *s)
                sc.add((sname, setting_name(*s)), gt, to_uint8(x[0]))
        print(f"[{key}] val {sname} 完了", flush=True)
    val = sc.means()
    overall = {}
    for s in settings:
        n = setting_name(*s)
        rows = [v for (sn, nn), v in val.items() if nn == n]
        tot = sum(v[3] for v in rows)
        overall[n] = [sum(v[i] * v[3] for v in rows) / tot for i in range(3)]
    # 選択は実際に使える設定（真値以外）から、val 全体の PSNR で
    usable = [s for s in settings if s[0] != "真値"]
    best = max(usable, key=lambda s: overall[setting_name(*s)][0])
    # テストでは、選んだ設定に加えて、比較のための設定も評価する
    test_settings = {best}
    test_settings.add(("E3-3", "MAD", 0.5, STEPS))  # 従来の提案手法の構成
    test_settings.add((best[0], best[1], 0.0, best[3]) if best[3] != 1 else (best[0], "-", 0.0, 1))
    test_settings.add(("推定NW", "-", 0.0, 1))  # 1 回予測（直接回帰に相当）
    test_settings = sorted(test_settings, key=lambda s: setting_name(*s))
    # 2) テスト
    sc = Scorer(dev)
    times: dict[str, list[float]] = {}
    for tname, paths, _ in test_sets():
        need_e33 = any(s[0] == "E3-3" for s in test_settings)
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(EDD_GT / f"{p.stem}.jpg", (100, 100))
            info = r.prepare(y, None, need_e33=need_e33)
            for s in test_settings:
                x = r.run(y, info, *s)
                sc.add((tname, setting_name(*s)), gt, to_uint8(x[0]))
        print(f"[{key}] test {tname} 完了", flush=True)
    # 3) 処理時間（EDD2020 の先頭 50 枚、推定を含む 1 枚あたり）
    paths = test_sets()[0][1][:50]
    for s in test_settings:
        ts = []
        for i, p in enumerate(paths):
            y = load_image(p, 100).unsqueeze(0).to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            info = r.prepare(y, None, need_e33=s[0] == "E3-3")
            x = r.run(y, info, *s)
            torch.cuda.synchronize()
            if i >= 5:  # 最初の数枚は準備の時間を含むので除く
                ts.append(time.perf_counter() - t0)
            del x
        times[setting_name(*s)] = [float(np.mean(ts))]
    return {
        "key": key,
        "name": MODELS[key][0],
        "source": src,
        "task": "diffusion",
        "val": {f"{a}|{b}": v for (a, b), v in val.items()},
        "val_overall": overall,
        "best": setting_name(*best),
        "est_err_sigma": {k: float(np.mean(v)) for k, v in est_err.items()},
        "noise_err": {k: float(np.mean(v)) for k, v in noise_err.items()},
        "test": {f"{a}|{b}": v for (a, b), v in sc.means().items()},
        "time": times,
    }


def evaluate_direct(key: str, model, dev: str, src: str) -> dict:
    sc = Scorer(dev)
    for tname, paths, _ in test_sets():
        for p in paths:
            y = load_image(p, 100).unsqueeze(0).to(dev)
            gt = load_gray(EDD_GT / f"{p.stem}.jpg", (100, 100))
            sc.add((tname, "直接回帰"), gt, to_uint8(model(y)[0]))
        print(f"[{key}] test {tname} 完了", flush=True)
    ts = []
    for i, p in enumerate(test_sets()[0][1][:50]):
        y = load_image(p, 100).unsqueeze(0).to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(y)
        torch.cuda.synchronize()
        if i >= 5:
            ts.append(time.perf_counter() - t0)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return {
        "key": key,
        "name": MODELS[key][0],
        "source": src,
        "task": "direct",
        "params_M": params,
        "test": {f"{a}|{b}": v for (a, b), v in sc.means().items()},
        "time": {"直接回帰": [float(np.mean(ts))]},
    }


def report() -> None:
    res = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("*.json"))
    }
    order = [k for k in MODELS if k in res]
    L = [
        "# 案 2・3（TransUNet と時刻条件付き NAFNet）と構成要素の寄与（2026-10-08）",
        "",
        "スクリプト: `experiments/2026-10-08_tc_eval.py`（学習: `experiments/2026-10-08_tc_training.sh`）。"
        "PSNR / SSIM / LPIPS。処理時間は RTX 4060 Ti で 1 枚あたり（推定を含む）。",
        "",
        "## 1. 使ったモデル",
        "",
        "| キー | モデル | 出典 |",
        "|---|---|---|",
    ]
    L += [f"| {k} | {res[k]['name']} | `{res[k]['source']}` |" for k in order]
    diff_keys = [k for k in order if res[k]["task"] == "diffusion"]
    if diff_keys:
        L += [
            "",
            "## 2. val（Cold Diffusion のモデル。全 val の平均、太字は PSNR で選んだ設定）",
            "",
        ]
        for k in diff_keys:
            r = res[k]
            L += [
                f"### {r['name']}",
                "",
                f"ボケの強さ σ の推定誤差（平均絶対値）: E3-3 {r['est_err_sigma']['E3-3']:.3f}、"
                f"推定NW {r['est_err_sigma']['推定NW']:.3f}。"
                f"雑音の推定誤差: MAD {r['noise_err']['MAD']:.4f}、推定NW {r['noise_err']['推定NW']:.4f}",
                "",
                "| 設定 | PSNR | SSIM | LPIPS |",
                "|---|---|---|---|",
            ]
            for n, v in sorted(r["val_overall"].items(), key=lambda kv: -kv[1][0]):
                b = "**" if n == r["best"] else ""
                L.append(f"| {b}{n}{b} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} |")
            L.append("")
    L += ["## 3. テスト", ""]
    tests = [t[0] for t in test_sets()]
    for tname in tests:
        L += [
            f"### {tname}",
            "",
            "| モデル | 設定 | PSNR | SSIM | LPIPS |",
            "|---|---|---|---|---|",
        ]
        for k in order:
            for key_s, v in res[k]["test"].items():
                tn, sn = key_s.split("|", 1)
                if tn != tname:
                    continue
                b = "（選んだ設定）" if sn == res[k].get("best") else ""
                L.append(f"| {res[k]['name']} | {sn}{b} | {v[0]:.2f} | {v[1]:.4f} | {v[2]:.4f} |")
        L.append("")
    L += ["## 4. 処理時間（1 枚あたり、秒）", "", "| モデル | 設定 | 時間 |", "|---|---|---|"]
    for k in order:
        for sn, v in res[k]["time"].items():
            L.append(f"| {res[k]['name']} | {sn} | {v[0]:.3f} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("✅", REPORT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report()
        return
    set_seed(42, True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        model, task, src = load_model(args.model, dev)
        if task == "diffusion":
            est_run = find_run("estimator")
            est = build_model("estimator").to(dev).eval()
            est.load_state_dict(
                torch.load(est_run / "checkpoints/last.pt", map_location=dev, weights_only=True)
            )
            res = evaluate_diffusion(args.model, model, est, dev, src)
            res["estimator"] = est_run.name
        else:
            res = evaluate_direct(args.model, model, dev, src)
    out = OUT_DIR / f"{args.model}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("✅", out)


if __name__ == "__main__":
    main()
