"""データセットの健全性チェック（読み取り専用）。

調べる項目:
  1. 壊れた画像（開けない・デコードできない）
  2. サイズ・色空間（PIL の mode）・拡張子のばらつき
  3. 画像とマスク（ラベル）の対応の欠落
  4. 分割内・分割間の重複（完全一致: MD5、ほぼ一致: 中央部の 256bit dHash のハミング距離）

例:
    python -m deblur.dataset_check \
        --split train=data/train_images \
        --split test_edd=data/EDD2020/originalImages:M1/EDD2020/masks \
        --split test_cvc=data/CVC-ColonDB/images:data/CVC-ColonDB/masks \
        --out results/dataset_check/report.md

--split は 名前=画像フォルダ[:マスクフォルダ]。マスクは「画像と同じ stem」または
「stem_<クラス名>」（EDD2020 形式）を対応とみなす。入力ファイルには一切書き込まない。
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from deblur.data import list_images


@dataclass
class ImageInfo:
    """画像 1 枚の検査結果。"""

    path: Path
    ok: bool
    error: str = ""
    mode: str = ""
    size: tuple[int, int] = (0, 0)
    md5: str = ""
    dhash: np.ndarray | None = None


@dataclass
class Split:
    """1 つの分割（train / test など）の検査結果。"""

    name: str
    image_dir: Path
    mask_dir: Path | None
    images: list[ImageInfo] = field(default_factory=list)
    masks: list[ImageInfo] = field(default_factory=list)


HASH_SIZE = 16  # 16x16 = 256bit
CENTER_CROP = 0.6  # 写っている領域のうち中央 60% だけを使う
BLACK_LEVEL = 20  # これ以下の画素は内視鏡画像の黒い枠とみなす


def dhash(img: Image.Image) -> np.ndarray:
    """写っている領域の中央部から作る 256bit 差分ハッシュ（packbits 済み uint8 配列）。

    内視鏡画像は黒い枠が大きく、画像全体や単純な中央切り出しで小さなハッシュを作ると、
    枠の形と明暗が似ているだけの別画像が大量に一致する。そのため、黒くない領域の
    外接矩形を求め、その中央部だけを 256bit でハッシュ化する。縮小・再圧縮・軽いぼかし
    には頑健（同一画像の加工版で距離 6〜14、別画像で 100 以上）。
    """
    gray = img.convert("L")
    bbox = gray.point(lambda v: 255 if v > BLACK_LEVEL else 0).getbbox() or (0, 0, *gray.size)
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    cw, ch = max(int(w * CENTER_CROP), 1), max(int(h * CENTER_CROP), 1)
    box = (x0 + (w - cw) // 2, y0 + (h - ch) // 2, x0 + (w + cw) // 2, y0 + (h + ch) // 2)
    small = gray.crop(box).resize((HASH_SIZE + 1, HASH_SIZE), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    return np.packbits(arr[:, 1:] > arr[:, :-1])


def inspect(path: Path) -> ImageInfo:
    """画像を開いて完全にデコードし、属性とハッシュを返す。"""
    try:
        data = path.read_bytes()
        with Image.open(path) as img:
            img.load()
            return ImageInfo(
                path=path,
                ok=True,
                mode=img.mode,
                size=img.size,
                md5=hashlib.md5(data).hexdigest(),
                dhash=dhash(img),
            )
    except Exception as e:  # noqa: BLE001  壊れ方は様々なのですべて記録する
        return ImageInfo(path=path, ok=False, error=f"{type(e).__name__}: {e}")


def scan(split: Split) -> None:
    """分割内の画像とマスクを全件検査する。"""
    paths = list_images(split.image_dir)
    split.images = [inspect(p) for p in tqdm(paths, desc=f"{split.name} images")]
    if split.mask_dir is not None:
        mpaths = list_images(split.mask_dir)
        split.masks = [inspect(p) for p in tqdm(mpaths, desc=f"{split.name} masks")]


def mask_pairing(split: Split) -> tuple[list[str], list[str]]:
    """(マスクの無い画像, 対応する画像の無いマスク) のファイル名を返す。"""
    image_stems = {i.path.stem for i in split.images}
    matched_images: set[str] = set()
    orphan_masks = []
    for m in split.masks:
        stem = m.path.stem
        owner = stem if stem in image_stems else None
        if owner is None and "_" in stem:
            prefix = stem.rsplit("_", 1)[0]
            owner = prefix if prefix in image_stems else None
        if owner is None:
            orphan_masks.append(m.path.name)
        else:
            matched_images.add(owner)
    missing = sorted(i.path.name for i in split.images if i.path.stem not in matched_images)
    return missing, sorted(orphan_masks)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def find_duplicates(
    items: list[tuple[str, ImageInfo]], threshold: int
) -> tuple[list[list[tuple[str, str]]], list[tuple[str, str, str, str, int]]]:
    """完全一致グループと、ハミング距離 threshold 以下の近似一致ペアを返す。

    Args:
        items: (分割名, 画像情報) のリスト。
        threshold: 近似一致とみなす dHash のハミング距離（0〜256）。
    """
    by_md5: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split_name, info in items:
        by_md5[info.md5].append((split_name, str(info.path)))
    exact = [group for group in by_md5.values() if len(group) > 1]

    # 完全一致は代表 1 枚だけ残して近似検索する
    reps = {}
    for split_name, info in items:
        reps.setdefault(info.md5, (split_name, info))
    rep_list = list(reps.values())
    hashes = np.stack([info.dhash for _, info in rep_list]) if rep_list else np.zeros((0, 32))
    near = []
    for i in range(len(rep_list)):
        dist = _POPCOUNT[np.bitwise_xor(hashes[i + 1 :], hashes[i])].sum(axis=1)
        for j in np.nonzero(dist <= threshold)[0]:
            a_split, a = rep_list[i]
            b_split, b = rep_list[i + 1 + j]
            near.append((a_split, str(a.path), b_split, str(b.path), int(dist[j])))
    return exact, near


def _fmt_counter(counter: Counter, top: int = 5) -> str:
    total = sum(counter.values())
    parts = [f"{k}: {v} ({v / total:.0%})" for k, v in counter.most_common(top)]
    rest = len(counter) - top
    return "、".join(parts) + (f"、他 {rest} 種" if rest > 0 else "")


def build_report(splits: list[Split], threshold: int) -> str:
    """Markdown のレポートを作る。"""
    lines = [
        "# データセット検査レポート",
        "",
        f"- 実行日時: {datetime.now():%Y-%m-%d %H:%M}",
        f"- 近似重複のしきい値: 写っている領域の中央 {CENTER_CROP:.0%} の dHash ハミング距離 ≤ {threshold}"
        f"（{HASH_SIZE * HASH_SIZE}bit 中）",
        "",
        "## 概要",
        "",
        "| 分割 | 画像フォルダ | 画像数 | 壊れた画像 | マスク数 | マスク無し画像 | 画像無しマスク |",
        "|---|---|---|---|---|---|---|",
    ]
    pairings = {}
    for s in splits:
        broken = sum(not i.ok for i in s.images)
        if s.mask_dir is not None:
            pairings[s.name] = mask_pairing(s)
            missing, orphan = pairings[s.name]
            mask_cols = f"{len(s.masks)} | {len(missing)} | {len(orphan)}"
        else:
            mask_cols = "– | – | –"
        lines.append(f"| {s.name} | `{s.image_dir}` | {len(s.images)} | {broken} | {mask_cols} |")

    lines += ["", "## 1. 壊れた画像", ""]
    any_broken = False
    for s in splits:
        for i in s.images + s.masks:
            if not i.ok:
                any_broken = True
                lines.append(f"- [{s.name}] `{i.path}`: {i.error}")
    if not any_broken:
        lines.append("なし（全画像をデコードできた）")

    lines += ["", "## 2. サイズ・色空間のばらつき", ""]
    for s in splits:
        ok = [i for i in s.images if i.ok]
        if not ok:
            continue
        sizes = Counter(f"{w}x{h}" for w, h in (i.size for i in ok))
        modes = Counter(i.mode for i in ok)
        exts = Counter(i.path.suffix.lower() for i in s.images)
        ws = np.array([i.size[0] for i in ok])
        hs = np.array([i.size[1] for i in ok])
        lines += [
            f"### {s.name}",
            f"- 色空間: {_fmt_counter(modes)}",
            f"- 拡張子: {_fmt_counter(exts)}",
            f"- サイズ: {len(sizes)} 種類（幅 {ws.min()}〜{ws.max()}、高さ {hs.min()}〜{hs.max()}）。"
            f"多い順: {_fmt_counter(sizes)}",
            f"- アスペクト比（幅/高さ）: {np.min(ws / hs):.2f}〜{np.max(ws / hs):.2f}"
            "（deblur は正方形 100x100 にリサイズするため、1 から離れるほど歪む）",
        ]
        if s.masks:
            mmodes = Counter(i.mode for i in s.masks if i.ok)
            lines.append(f"- マスクの色空間: {_fmt_counter(mmodes)}")
            img_size = {i.path.stem: i.size for i in ok}
            mismatch = []
            for m in s.masks:
                stem = m.path.stem if m.path.stem in img_size else m.path.stem.rsplit("_", 1)[0]
                if m.ok and stem in img_size and m.size != img_size[stem]:
                    mismatch.append(f"`{m.path.name}` {m.size} ≠ 画像 {img_size[stem]}")
            lines.append(f"- 画像とサイズが違うマスク: {len(mismatch)} 件")
            lines += [f"  - {x}" for x in mismatch[:20]]
        lines.append("")

    lines += ["## 3. ラベル（マスク）の欠落", ""]
    if not pairings:
        lines.append("マスクフォルダの指定なし")
    for name, (missing, orphan) in pairings.items():
        lines.append(f"### {name}")
        lines.append(f"- マスクの無い画像: {len(missing)} 件")
        lines += [f"  - `{x}`" for x in missing[:30]]
        lines.append(f"- 対応する画像の無いマスク: {len(orphan)} 件")
        lines += [f"  - `{x}`" for x in orphan[:30]]
        lines.append("")

    items = [(s.name, i) for s in splits for i in s.images if i.ok]
    exact, near = find_duplicates(items, threshold)
    cross_exact = [g for g in exact if len({sp for sp, _ in g}) > 1]
    cross_near = [p for p in near if p[0] != p[2]]
    lines += [
        "## 4. 重複・データリーク",
        "",
        f"- 完全一致（MD5）のグループ: {len(exact)}（うち分割をまたぐもの **{len(cross_exact)}**）",
        f"- 近似一致のペア: {len(near)}（うち分割をまたぐもの **{len(cross_near)}**）",
        "",
    ]
    if cross_exact or cross_near:
        lines.append("### 分割をまたぐ重複（データリークの疑い）")
        for g in cross_exact[:50]:
            lines.append("- 完全一致: " + " / ".join(f"[{sp}] `{p}`" for sp, p in g))
        for a_sp, a, b_sp, b, d in sorted(cross_near, key=lambda x: x[4])[:50]:
            lines.append(f"- 距離 {d}: [{a_sp}] `{a}` ↔ [{b_sp}] `{b}`")
        lines.append("")
    within = [g for g in exact if len({sp for sp, _ in g}) == 1]
    within_near = [p for p in near if p[0] == p[2]]
    if within or within_near:
        lines.append("### 分割内の重複（上位 20 件）")
        for g in within[:20]:
            lines.append("- 完全一致: " + " / ".join(f"`{p}`" for _, p in g))
        for a_sp, a, _, b, d in sorted(within_near, key=lambda x: x[4])[:20]:
            lines.append(f"- [{a_sp}] 距離 {d}: `{a}` ↔ `{b}`")
    lines += [
        "",
        "> 近似一致は dHash による候補であり、確定ではない。リーク判定の前に画像を目視で確認すること。",
    ]
    return "\n".join(lines) + "\n"


def parse_split(text: str) -> Split:
    """'名前=画像フォルダ[:マスクフォルダ]' を解釈する。"""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"名前=フォルダ 形式で指定してください: {text}")
    name, dirs = text.split("=", 1)
    image_dir, _, mask_dir = dirs.partition(":")
    return Split(name, Path(image_dir), Path(mask_dir) if mask_dir else None)


def main() -> None:
    """コマンドライン入口。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--split", type=parse_split, action="append", required=True)
    parser.add_argument(
        "--threshold", type=int, default=20, help="近似重複の dHash 距離（256bit 中、既定 20）"
    )
    parser.add_argument("--out", type=Path, required=True, help="レポート（.md）の保存先")
    args = parser.parse_args()

    for split in args.split:
        scan(split)
    report = build_report(args.split, args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"✅ レポート: {args.out}")


if __name__ == "__main__":
    main()
