"""高解像度・カラーの検証のテスト画像と検証用の画像を作る（2026-11-28、査読者 1 の 2・査読者 3 の M4）。

大きさは 480×480（最初 512 にしたが、EDD2020 の 146 枚〔短辺 480〕と CVC-ColonDB の全て〔短辺 500〕が拡大なしでは作れなかったため）。
ボケの強さは 100×100 の σ の 4.8 倍（480 / 100）。学習（*_hr256.yaml、σ ≤ 10.24 画素）の範囲に入る。

正解: 元の画像を縦横比を保って短辺 480 に縮め（拡大はしない。短辺が 480 未満の画像は使わない）、中央の 480×480 を切り出した RGB。
  100×100 の検証は縦横比を変えて縮めていたが、高解像度の学習（configs/*_hr256.yaml）は縦横比を保つので、テストもそれに合わせた。
劣化: 3 色とも同じ σ のガウシアン（deblur.diffusion.BlurringDiffusion と同じカーネル 101・reflect）＋色ごとに独立なガウスノイズ。
  ボケの強さは 100×100 の σ の 4.8 倍（480 / 100）。乱数は画像名から決める（zlib.crc32）。8bit の PNG で保存。
集合:
  edd_main      EDD2020 386 枚、σ = 2.0 × 4.8、雑音 0.02（表 2 に対応）
  edd_noise0.05 EDD2020 の 97 枚（splits/edd_sweep.txt）、σ = 2.0 × 4.8、雑音 0.05
  edd_sigma1.0  EDD2020 の 97 枚、σ = 1.0 × 4.8、雑音 0.02（中くらいのボケ）
  cvc_main      CVC-ColonDB 379 枚（574×500）、σ = 2.0 × 4.8、雑音 0.02（別のデータ）
  val_main      val の 40 枚（splits/val.txt のうち短辺 480 以上の先頭 40 枚、正解は data/train_images）、σ = 2.0 × 4.8、雑音 0.02（学習の収束の確認と値の選択）
  val_sigma1.0  同じ 40 枚、σ = 1.0 × 4.8、雑音 0.02
出力: derived/hr480/<集合>/{gt,blurry}/<stem>.png、derived/hr480/<集合>/README.txt
実行: python experiments/2026-11-28_hires_data.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblur.data import read_file_list  # noqa: E402
from deblur.diffusion import BlurringDiffusion  # noqa: E402

OUT = ROOT / "derived/hr480"
SIZE = 480
SCALE = SIZE / 100
EDD = ROOT / "data/EDD2020/originalImages"
CVC = ROOT / "data/CVC-ColonDB/images"
VAL_SRC = Path("data/train_images")  # 読み取りのみ


def gt_image(path: Path) -> Image.Image | None:
    img = Image.open(path).convert("RGB")
    short = min(img.size)
    if short < SIZE:
        return None
    s = SIZE / short
    img = img.resize(
        (round(img.width * s), round(img.height * s)), Image.Resampling.BICUBIC, reducing_gap=3.0
    )
    left, top = (img.width - SIZE) // 2, (img.height - SIZE) // 2
    return img.crop((left, top, left + SIZE, top + SIZE))


def degrade(gt: Image.Image, sigma100: float, noise: float, key: str) -> Image.Image:
    x = torch.from_numpy(np.asarray(gt, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    sigma = sigma100 * SCALE
    d = BlurringDiffusion(sigma, sigma, 1)
    y = d.blur(x, torch.zeros(1, dtype=torch.long))
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    y = y + torch.randn(y.shape, generator=g) * noise
    arr = ((y[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    return Image.fromarray(arr, mode="RGB")


def degrade_poisson(gt: Image.Image, sigma100: float, peak: float, key: str) -> Image.Image:
    """ボケのあとに、[0,1] の明るさ × peak を平均とするポアソンノイズ（§61 と同じ作り方）。"""
    x = torch.from_numpy(np.asarray(gt, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    sigma = sigma100 * SCALE
    b01 = (
        (BlurringDiffusion(sigma, sigma, 1).blur(x, torch.zeros(1, dtype=torch.long)) + 1) / 2
    ).clamp(0, 1)
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    y = torch.poisson(b01 * peak, generator=g) / peak * 2 - 1
    arr = ((y[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    return Image.fromarray(arr, mode="RGB")


def make(
    name: str,
    paths: list[Path],
    sigma100: float,
    noise: float,
    note: str,
    poisson: float | None = None,
) -> None:
    out = OUT / name
    readme = out / "README.txt"
    if readme.exists() and not (poisson and "修正済み" not in readme.read_text(encoding="utf-8")):
        print(f"  {name}: 作成済み")
        return
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "blurry").mkdir(parents=True, exist_ok=True)
    used, skipped = 0, []
    for p in paths:
        gt = gt_image(p)
        if gt is None:
            skipped.append(p.name)
            continue
        gt.save(out / "gt" / f"{p.stem}.png")
        key = f"hr480/{name}/{p.stem}"
        y = (
            degrade_poisson(gt, sigma100, poisson, key)
            if poisson
            else degrade(gt, sigma100, noise, key)
        )
        y.save(out / "blurry" / f"{p.stem}.png")
        used += 1
    (out / "README.txt").write_text(
        f"{note}\nσ = {sigma100} × {SCALE:.2f} = {sigma100 * SCALE:.4f} 画素、"
        f"{f'ポアソン（ピーク {poisson}）' if poisson else f'雑音 {noise}'}、{used} 枚"
        f"（短辺が {SIZE} 未満で除いた画像 {len(skipped)} 枚: {', '.join(skipped) or 'なし'}）。"
        "experiments/2026-11-28_hires_data.py で作成。"
        + ("（2026-11-29 修正済み: 最初の版はポアソンの雑音が入っていなかった）" if poisson else "")
        + "\n",
        encoding="utf-8",
    )
    print(f"  {name}: {used} 枚（除外 {len(skipped)}）", flush=True)


def main() -> None:
    edd = sorted(EDD.glob("*.jpg"))
    stems = [
        Path(s.strip()).stem
        for s in (ROOT / "splits/edd_sweep.txt").read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.startswith("#")
    ]
    sweep = [EDD / f"{s}.jpg" for s in stems]
    cvc = sorted(CVC.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    val = [
        p
        for p in read_file_list(VAL_SRC, ROOT / "splits/val.txt")
        if min(Image.open(p).size) >= SIZE
    ][:40]
    make("edd_main", edd, 2.0, 0.02, "EDD2020 の全 386 枚（正解は data/EDD2020/originalImages）。")
    make("edd_noise0.05", sweep, 2.0, 0.05, "EDD2020 の 97 枚（splits/edd_sweep.txt）。")
    make("edd_sigma1.0", sweep, 1.0, 0.02, "EDD2020 の 97 枚（splits/edd_sweep.txt）。")
    # 学習の範囲を超える雑音（2026-11-29、§72）
    make(
        "edd_noise0.1",
        sweep,
        2.0,
        0.1,
        "EDD2020 の 97 枚（splits/edd_sweep.txt）。学習の範囲（≤ 0.05）を超える雑音。",
    )
    make(
        "edd_poisson300",
        sweep,
        2.0,
        0.0,
        "EDD2020 の 97 枚（splits/edd_sweep.txt）。ポアソン（ピーク 300、§61 と同じ）。",
        poisson=300.0,
    )
    make(
        "edd_poisson1000",
        sweep,
        2.0,
        0.0,
        "EDD2020 の 97 枚（splits/edd_sweep.txt）。ポアソン（ピーク 1000）。",
        poisson=1000.0,
    )
    # 雑音の強さを 100×100 とそろえた集合（2026-11-29、§73）。100×100 の雑音 n は、同じ写り方の構造に対して 480 四方の 4.8·n にあたる。
    # ポアソンのピークは 1 / 4.8² 倍（雑音の標準偏差が 4.8 倍）。val は τ などを選ぶため。
    for n100 in (0.02, 0.05, 0.1):
        make(
            f"edd_eqnoise{n100}",
            sweep,
            2.0,
            round(n100 * 4.8, 4),
            f"EDD2020 の 97 枚。100×100 の雑音 {n100} と同じ強さ（× 4.8）。",
        )
    for peak100 in (300.0, 1000.0):
        make(
            f"edd_eqpoisson{int(peak100)}",
            sweep,
            2.0,
            0.0,
            f"EDD2020 の 97 枚。100×100 のポアソン（ピーク {int(peak100)}）と同じ強さ（ピーク ÷ 4.8²）。",
            poisson=round(peak100 / 4.8**2, 3),
        )
    make(
        "val_eqnoise0.02",
        val,
        2.0,
        0.096,
        "val の 40 枚。100×100 の雑音 0.02 と同じ強さ（0.096）。",
    )
    make(
        "val_eqnoise0.02_sigma1.0",
        val,
        1.0,
        0.096,
        "val の 40 枚。σ = 1.0 相当、100×100 の雑音 0.02 と同じ強さ（0.096）。",
    )
    make("cvc_main", cvc, 2.0, 0.02, "CVC-ColonDB の 379 枚（正解は data/CVC-ColonDB/images）。")
    make(
        "val_main",
        val,
        2.0,
        0.02,
        "val の 40 枚（splits/val.txt のうち短辺 480 以上の先頭 40 枚、正解は data/train_images）。",
    )
    make(
        "val_sigma1.0",
        val,
        1.0,
        0.02,
        "val の 40 枚（splits/val.txt のうち短辺 480 以上の先頭 40 枚）。",
    )


if __name__ == "__main__":
    main()
