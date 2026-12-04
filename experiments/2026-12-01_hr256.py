"""256×256 のカラーでの評価（査読者 3 の M4「可能なら 256×256 の入力で実験」、2026-12-01、研究メモ §93）。

高解像度のモデル（configs/*_hr256.yaml、256×256 の切り出しで学習）を、学習と同じ大きさの 256×256 の画像で評価する。
480×480 の評価（§70〜§73、hires_eval・hires_reselect・hires_baselines_eval）と同じ手順で、次だけを変える。
  データ   derived/hr256/: 正解は短辺 256 に縮めて中央 256×256。ボケの強さは 100×100 の σ の 2.56 倍、雑音は 1 画素あたり同じ（0.02・0.05）。
           集合は edd_main（386 枚）・edd_noise0.05・edd_sigma1.0（各 97 枚）・cvc_main（379 枚）・val_main・val_sigma1.0（各 40 枚）。
  評価     端の 20 画素を除いた中央 216×216（100×100 の 8 画素に相当）。
  選び直し τ と RL-DC の有無を val で選ぶ（hires_reselect と同じ規則）→ テストで 1 回だけ評価。
  比較     hires_baselines_eval と同じ手法（NAFNet・条件付き DDPM・InDI・RDDM 5/50・元の Cold Diffusion・提案手法）。
           提案手法は「100×100 の設定」と「256 で選び直した設定」の両方。

実行: DEBLUR_TRAIN_SPLIT=1 python experiments/2026-12-01_hr256.py --part data|reselect|baselines [--smoke]
出力: derived/hr256/、results/hr256/、results/hr256_{reselect,baselines}_2026-12-01{,_smoke}.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import read_file_list  # noqa: E402

DATA = ROOT / "derived/hr256"
OUT = ROOT / "results/hr256"
SIZE = 256
BORDER = 20


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data() -> None:
    hd = _load("hd", "2026-11-28_hires_data.py")
    hd.OUT, hd.SIZE, hd.SCALE = DATA, SIZE, SIZE / 100
    edd = sorted(hd.EDD.glob("*.jpg"))
    stems = [
        Path(s.strip()).stem
        for s in (ROOT / "splits/edd_sweep.txt").read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]
    sweep = [hd.EDD / f"{s}.jpg" for s in stems]
    cvc = sorted(hd.CVC.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    val = [
        p
        for p in read_file_list(hd.VAL_SRC, ROOT / "splits/val.txt")
        if min(Image.open(p).size) >= SIZE
    ][:40]
    note = "256×256（experiments/2026-12-01_hr256.py、§93）。"
    hd.make("edd_main", edd, 2.0, 0.02, note + "EDD2020 の全 386 枚。")
    hd.make("edd_noise0.05", sweep, 2.0, 0.05, note + "EDD2020 の 97 枚（splits/edd_sweep.txt）。")
    hd.make("edd_sigma1.0", sweep, 1.0, 0.02, note + "EDD2020 の 97 枚（splits/edd_sweep.txt）。")
    hd.make("cvc_main", cvc, 2.0, 0.02, note + "CVC-ColonDB の 379 枚。")
    hd.make("val_main", val, 2.0, 0.02, note + "val の 40 枚（splits/val.txt の先頭 40 枚）。")
    hd.make("val_sigma1.0", val, 1.0, 0.02, note + "val の 40 枚。")


def patch(he) -> None:
    he.DATA, he.BORDER = DATA, BORDER


def reselect(smoke: bool) -> None:
    rs = _load("rs", "2026-11-29_hires_reselect.py")
    patch(rs.he)
    rs.OUT = OUT
    rs.REPORT = ROOT / "results/hr256_reselect_2026-12-01.md"
    sfx = "_smoke" if smoke else ""
    OUT.mkdir(parents=True, exist_ok=True)
    val = rs.evaluate(rs.he.VAL_SETS, {k: rs.settings() for k in rs.PREDS}, smoke)
    (OUT / f"reselect_val{sfx}.json").write_text(json.dumps(val, ensure_ascii=False), "utf-8")
    sel = rs.select(val)
    cfgs = {k: list(dict.fromkeys([sel[k], (0.004, True), (1.0, False)])) for k in rs.PREDS}
    test = rs.evaluate(rs.he.TEST_SETS, cfgs, smoke)
    (OUT / f"reselect_test{sfx}.json").write_text(json.dumps(test, ensure_ascii=False), "utf-8")
    (OUT / f"selected{sfx}.json").write_text(json.dumps(sel), "utf-8")
    print(rs.report(val, test, sel, smoke))


def baselines(smoke: bool) -> None:
    hb = _load("hb", "2026-11-30_hires_baselines_eval.py")
    patch(hb.he)
    sfx = "_smoke" if smoke else ""
    sel = json.loads((OUT / f"selected{sfx}.json").read_text("utf-8"))
    import math

    import torch

    from deblur.noise import QUANTIZATION_STD, carry_from_noise

    base_run_all = hb.Runner.run_all

    @torch.no_grad()
    def run_all(self, y):
        """予測ネットワークごとに、256 で選び直した τ と RL-DC の有無を使う。"""
        out = base_run_all(self, y)
        t_hat, n = self.last["t_hat"], self.last["noise_hat"]
        s_tot = math.sqrt(n**2 + QUANTIZATION_STD**2)
        for k, (tau, rl) in sel.items():
            lam = carry_from_noise(torch.tensor([n], device=self.dev), hb.ri.STEPS, tau)
            on = rl and float(self.d.sigmas[t_hat]) >= hb.nf.S0[k] * hb.he.SCALE
            variant = f"最後は外す（α={hb.nf.ALPHAS[k]}）" if on else "RL-DC なし"
            out[f"{k}_hr"] = hb.ri.restore(self.m[k][0], self.d, y, t_hat, s_tot, lam, variant)[0]
        return out

    hb.Runner.run_all = run_all
    hb.OUT = OUT
    hb.REPORT = ROOT / "results/hr256_baselines_2026-12-01.md"
    res = hb.evaluate(smoke)
    (OUT / f"baselines{sfx}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    print(hb.report(res, smoke))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("data", "reselect", "baselines"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.part == "data":
        data()
        return
    assert os.environ.get("DEBLUR_TRAIN_SPLIT") == "1"
    {"reselect": reselect, "baselines": baselines}[a.part](a.smoke)


if __name__ == "__main__":
    main()
