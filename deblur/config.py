"""YAML 設定ファイルの読み込みとコマンドライン上書き。

使い方:
    cfg = load_config("configs/cold_rl.yaml", ["train.epochs=3", "seed=1"])
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """データセットの場所と前処理。"""

    train_dir: str | None = None
    # train_dir 内の学習に使うファイル名の一覧（1 行 1 ファイル）。None なら train_dir の全画像
    train_list: str | None = None
    # 検証用（val）のファイル名の一覧。ハイパーパラメータの選択はこちらで行う
    val_list: str | None = None
    test_blurry_dir: str | None = None
    test_gt_dir: str | None = None
    img_size: int = 100
    in_channels: int = 1
    # 学習画像の前処理（2026-10-19、研究メモ §39）。False が元の処理（縦横比を変えて img_size 四方に縮小、拡張なし）
    # keep_aspect: 縦横比を保って短辺を img_size に縮小し、img_size 四方をランダムに切り抜く
    keep_aspect: bool = False
    # augment: 左右反転と 90° 回転の 8 通りからランダムに 1 つ
    augment: bool = False
    # 高解像度の学習（2026-11-28）: keep_aspect と一緒に使い、短辺を min(元の短辺, resize_short_max) に縮めてから
    # img_size 四方を切り抜く（拡大しない）。preload: False なら毎回ファイルから読む（大きな画像でメモリが足りないとき）
    resize_short_max: int | None = None
    preload: bool = True


@dataclass
class DiffusionConfig:
    """Cold Diffusion の劣化過程。"""

    sigma_start: float = 0.02
    sigma_end: float = 2.0
    # checkpoints_transu-net は T=50 で学習されている（2026-10-03 に実測で確認）
    num_timesteps: int = 50
    kernel_size: int = 101
    train_noise_level: float = 0.05
    # "scaled_t": level·t/T（元実装）/ "uniform": 全ての t で U(0, level)（ノイズ耐性）
    train_noise_mode: str = "scaled_t"
    # "l1_tv": L1 + tv_weight·TV（元実装・論文）/ "mse"
    loss_type: str = "l1_tv"
    tv_weight: float = 0.05
    # 劣化の種類: "gaussian"（σ_t のガウシアン、これまでの全ての実験）/ "mixed"（画像ごとにガウシアンか動きボケ、2026-11-29）/ "motion"（長さ ℓ_t の直線の動きボケ、
    # 向きは画像ごとに一様乱数。deblur.diffusion.MotionDiffusion、2026-10-11）
    kind: str = "gaussian"
    # kind=motion: t=T−1 の動きの長さ（100×100 上の画素）と、カーネルの一辺
    motion_max_len: float = 15.0
    motion_kernel_size: int = 31
    # 条件付き DDPM（比較手法、deblur.ddpm）: 雑音の拡散の時刻の数と β の線形スケジュール（Ho et al. 2020 と同じ）
    ddpm_timesteps: int = 1000
    ddpm_beta_start: float = 1e-4
    ddpm_beta_end: float = 0.02


@dataclass
class TrainConfig:
    """学習ハイパーパラメータ。"""

    epochs: int = 51
    batch_size: int = 1
    lr: float = 1e-4
    num_workers: int = 2
    save_every: int = 10
    max_steps_per_epoch: int | None = None
    # 以下は比較手法（NAFNet・Restormer）の学習（deblur.train_supervised）で使う
    # "adam"（Cold Diffusion の元実装）/ "adamw"（NAFNet・Restormer の論文）
    optimizer: str = "adam"
    weight_decay: float = 0.0
    # AdamW の β2（NAFNet の論文は 0.9、Restormer の論文は 0.999）
    adam_beta2: float = 0.999
    # "constant" / "cosine"（最後に min_lr まで下げる）
    lr_schedule: str = "constant"
    min_lr: float = 1e-7
    # GPU メモリの上限（全体に対する割合）。None なら制限しない。ほかの実験と GPU を共有するため
    gpu_memory_fraction: float | None = None
    # このファイルがある間は学習を一時停止して GPU メモリを解放する（リポジトリのルートからの相対パス）
    pause_file: str = "runs/PAUSE_TRAINING"
    # 学習の初めに読み込む重み（run のディレクトリ。checkpoints/last.pt を読む）。形の合わない層は読まない。
    # 動画のボケでの学習（experiments/2026-10-12_video_train.py）で、動きボケ版から始めるのに使う
    init_from: str | None = None
    # 重みの指数移動平均（EMA）の減衰率。0 なら使わない。使うと checkpoints/ema_*.pt も保存する（条件付き DDPM 用）
    ema_decay: float = 0.0


@dataclass
class InferConfig:
    """推論時のサンプリングと RL 補正。"""

    checkpoint: str | None = None
    # "improved": x_{t-1} = x_t − D(x̂0,t) + D(x̂0,t−1)（元実装）/ "naive": x_{t-1} = D(x̂0,t−1)
    sampler: str = "improved"
    # 推論のステップ数（None なら全 T）。T−1..0 から等間隔に選ぶ。例: T=50 で学習し 5 ステップで推論
    num_steps: int | None = None
    # 更新式 x_{t'} = D(x̂0,t') + carry·(x_t − D(x̂0,t))。None なら sampler に従う（improved=1, naive=0）
    carry: float | None = None
    # carry を入力の推定ノイズから画像ごとに決める（deblur.noise）。None なら使わない。
    # λ = min(1, (tau/σ̂)^(1/(S−1)))。ノイズがなければ λ=1（元の更新式）
    carry_tau: float | None = None
    rl_alpha: float = 0.2
    rl_iterations: int = 20
    # まとめて処理する枚数（1 なら元実装と完全に同じ数値）
    batch_size: int = 1


@dataclass
class ModelConfig:
    """ネットワークの種類。"""

    # "cold_unet"（提案手法の時刻条件付き U-Net）/ "nafnet" / "restormer"（比較手法、直接ボケを除く教師あり学習）
    # / "cold_nafnet"（時刻条件付き NAFNet を Cold Diffusion の予測に使う）/ "estimator"（ボケの強さと雑音の量の推定）
    arch: str = "cold_unet"
    # ネットワークのコンストラクタに渡す引数（例: {attn: none}）。deblur.models.build_model を参照
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """1 回の実験の全設定。runs/<id>/config.yaml にそのまま保存される。"""

    name: str = "exp"
    seed: int = 42
    deterministic: bool = True
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)

    def to_dict(self) -> dict[str, Any]:
        """辞書に変換する。"""
        return asdict(self)


def _parse_value(text: str) -> Any:
    """上書き値を YAML として解釈する（数値・bool・null・リストに対応）。"""
    return yaml.safe_load(text)


def _apply_override(raw: dict[str, Any], override: str) -> None:
    """'a.b.c=value' 形式の上書きを辞書に適用する。"""
    if "=" not in override:
        raise ValueError(f"上書きは key=value 形式で指定してください: {override}")
    key, value = override.split("=", 1)
    node = raw
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = _parse_value(value)


def _build(cls: type, raw: dict[str, Any]) -> Any:
    """辞書から dataclass を再帰的に生成する。未知のキーはエラーにする。"""
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise KeyError(f"{cls.__name__} に存在しない設定キー: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        default = getattr(cls(), name)
        kwargs[name] = _build(type(default), value) if is_dataclass(default) else value
    return cls(**kwargs)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """YAML を読み込み、上書きを適用して ExperimentConfig を返す。"""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    raw = copy.deepcopy(raw)
    for override in overrides or []:
        _apply_override(raw, override)
    return _build(ExperimentConfig, raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """設定を YAML として保存する。"""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
