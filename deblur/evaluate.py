"""復元画像を正解画像と比較し PSNR / SSIM / LPIPS を計算する。

例:
    python -m deblur.evaluate --pred runs/<id>/restored/alpha0.2_iter20 \
        --gt data/EDD2020/originalImages

ペアリングはファイル名の stem で行う（復元側の末尾 _restored / _restored_single は除去）。
並び順での対応付けはしない。GT はボケ画像生成・学習と同じ前処理（グレースケール化→
PIL バイリニア縮小。torchvision の Resize(antialias=True) と同じ）で復元画像と同じ
サイズにしてから比較する。

出力: <run>/eval/<tag>/per_image.csv と summary.json
      （--pred が runs/ の外なら --out で出力先を指定）
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from deblur.data import list_images
from deblur.metrics import LPIPSMetric, psnr, ssim

SUFFIX_RE = re.compile(r"_restored(_single)?$")


def pair_files(pred_dir: Path, gt_dir: Path) -> list[tuple[Path, Path]]:
    """stem が一致する (予測, GT) の組を返す。対応しないファイルがあればエラーにする。"""
    gt_by_stem = {p.stem: p for p in list_images(gt_dir)}
    pairs = []
    missing = []
    for pred in list_images(pred_dir):
        stem = SUFFIX_RE.sub("", pred.stem)
        if stem in gt_by_stem:
            pairs.append((pred, gt_by_stem[stem]))
        else:
            missing.append(pred.name)
    if missing:
        raise FileNotFoundError(f"GT が見つからない予測画像 {len(missing)} 枚: {missing[:5]} ...")
    return pairs


def load_gray(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """画像をグレースケール uint8 で読む。size 指定時はバイリニアで縮小する。"""
    img = Image.open(path).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.array(img)


def evaluate(pred_dir: Path, gt_dir: Path, out_dir: Path) -> dict[str, object]:
    """全ペアを評価して per_image.csv と summary.json を書き、要約を返す。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_metric = LPIPSMetric(device)
    pairs = pair_files(pred_dir, gt_dir)
    rows = []
    for pred_path, gt_path in pairs:
        pred = load_gray(pred_path)
        gt = load_gray(gt_path, (pred.shape[1], pred.shape[0]))
        rows.append(
            {
                "file": gt_path.name,
                "PSNR": psnr(gt, pred),
                "SSIM": ssim(gt, pred),
                "LPIPS": lpips_metric(gt, pred),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "pred_dir": str(pred_dir),
        "gt_dir": str(gt_dir),
        "n": len(rows),
    }
    for key in ("PSNR", "SSIM", "LPIPS"):
        values = np.array([r[key] for r in rows], dtype=np.float64)
        summary[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def default_out_dir(pred_dir: Path) -> Path | None:
    """runs/<id>/restored/<tag> なら runs/<id>/eval/<tag> を返す。"""
    if pred_dir.parent.name == "restored":
        return pred_dir.parent.parent / "eval" / pred_dir.name
    return None


def main() -> None:
    """コマンドライン入口。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--pred", type=Path, required=True, help="復元画像フォルダ")
    parser.add_argument("--gt", type=Path, required=True, help="正解画像フォルダ")
    parser.add_argument("--out", type=Path, help="出力先（省略時 <run>/eval/<tag>）")
    args = parser.parse_args()

    out_dir = args.out or default_out_dir(args.pred)
    if out_dir is None:
        parser.error("--pred が runs/<id>/restored/<tag> でない場合は --out を指定してください")
    summary = evaluate(args.pred, args.gt, out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"✅ 評価結果: {out_dir}")


if __name__ == "__main__":
    main()
