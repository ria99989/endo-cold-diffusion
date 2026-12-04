"""実験ディレクトリ runs/<日時>_<名前>/ の作成と環境情報の記録。"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from deblur.config import ExperimentConfig, save_config

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"


def _git_info() -> dict[str, str | bool]:
    """現在のコミットと未コミット変更の有無を返す。"""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def environment_info() -> dict[str, object]:
    """再現性のための実行環境情報。"""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git": _git_info(),
        "argv": sys.argv,
    }


def pip_freeze() -> str:
    """実行中の Python 環境に入っているパッケージと版の一覧（pip freeze の出力）。"""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return f"# pip freeze に失敗: {result.stderr.strip()}\n"
    return result.stdout


def create_run_dir(cfg: ExperimentConfig) -> Path:
    """新しい実験ディレクトリを作り、config.yaml・env.json・requirements.txt を保存して返す。

    環境変数 DEBLUR_RUNS_DIR（例: runs）があれば実体をそこに作り、runs/<id> にはその
    シンボリックリンクを置く（C: の空きが少ないため。2026-10-11、ユーザーの提案）。runs/<id> の形のまま
    参照できるので、評価スクリプトの run の探し方（runs/*_<name>）は変えなくてよい。
    """
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.name}"
    run_dir = RUNS_DIR / run_id
    external = os.environ.get("DEBLUR_RUNS_DIR")
    if external:
        target = Path(external) / run_id
        target.mkdir(parents=True, exist_ok=False)
        RUNS_DIR.mkdir(exist_ok=True)
        run_dir.symlink_to(target, target_is_directory=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    save_config(cfg, run_dir / "config.yaml")
    with open(run_dir / "env.json", "w", encoding="utf-8") as f:
        json.dump(environment_info(), f, ensure_ascii=False, indent=2)
    (run_dir / "requirements.txt").write_text(pip_freeze(), encoding="utf-8")
    return run_dir
