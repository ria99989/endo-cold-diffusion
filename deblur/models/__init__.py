"""モデル定義。"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from deblur.models.estimator import DegradationEstimator
from deblur.models.nafnet import NAFNet
from deblur.models.restormer import Restormer
from deblur.models.unet import Unet

__all__ = ["DegradationEstimator", "NAFNet", "Restormer", "Unet", "build_model", "task_of"]

# arch ごとの学習の種類:
#   "direct"    … ボケ画像から鮮明な画像を 1 回で出す（比較手法）
#   "diffusion" … 時刻 t を条件に x̂0 を予測する Cold Diffusion の予測ネットワーク（提案手法）
#   "estimator" … ボケの強さと雑音の量の推定（案 3）
#   "cond_ddpm" … ボケ画像を条件にした DDPM（比較手法。雑音 ε を予測する。deblur.ddpm）
TASKS = {
    "nafnet": "direct",
    "restormer": "direct",
    "cold_unet": "diffusion",
    "cold_nafnet": "diffusion",
    "estimator": "estimator",
    "cond_ddpm_nafnet": "cond_ddpm",
    # 査読への対応（2026-11-27）: 少ステップの比較手法と、知覚的な損失の直接回帰（deblur.fewstep）
    "indi_nafnet": "indi",
    "rddm_nafnet": "rddm",
    "nafnet_perceptual": "direct_lpips",
}


def task_of(arch: str) -> str:
    if arch not in TASKS:
        raise ValueError(f"未知の arch: {arch}")
    return TASKS[arch]


def build_model(arch: str, in_channels: int = 1, kwargs: dict[str, Any] | None = None) -> nn.Module:
    """設定（model.arch・model.kwargs）からネットワークを作る。kwargs はタプルの引数をリストで書いてよい。"""
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in (kwargs or {}).items()}
    if arch == "nafnet":
        return NAFNet(in_channels=in_channels, **kw)
    if arch == "restormer":
        return Restormer(in_channels=in_channels, **kw)
    if arch == "cold_unet":
        return Unet(im_channels=in_channels, **kw)
    if arch == "cold_nafnet":
        return NAFNet(in_channels=in_channels, time_cond=True, **kw)
    if arch == "cond_ddpm_nafnet":
        # 時刻条件付き NAFNet と同じ構成で、入力は [x_t, ボケ画像]、出力は ε（入力を足さない）
        return NAFNet(
            in_channels=2 * in_channels,
            time_cond=True,
            out_channels=in_channels,
            residual=False,
            **kw,
        )
    if arch == "indi_nafnet":
        # InDI: 時刻条件付き NAFNet と同じ構成（入力 x_t、出力 x̂、入力を足す）。時刻は t·999 の連続値
        return NAFNet(in_channels=in_channels, time_cond=True, **kw)
    if arch == "rddm_nafnet":
        # RDDM: 入力 [x_t, ボケ画像]、出力 [残差, ε] の 2 チャネル（入力を足さない）
        return NAFNet(
            in_channels=2 * in_channels,
            time_cond=True,
            out_channels=2 * in_channels,
            residual=False,
            **kw,
        )
    if arch == "nafnet_perceptual":
        # 直接回帰の NAFNet と同じ構成。損失だけが違う（L1 ＋ LPIPS）
        return NAFNet(in_channels=in_channels, **kw)
    if arch == "estimator":
        return DegradationEstimator(in_channels=in_channels, **kw)
    raise ValueError(f"未知の arch: {arch}")


def build_supervised(arch: str, in_channels: int = 1, kwargs: dict[str, Any] | None = None):
    """比較手法のネットワーク（ボケ画像から鮮明な画像を直接出力する）を作る。"""
    return build_model(arch, in_channels, kwargs)
