from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from src.config import KMEANS_MODEL_PATH, MODEL_DIR, MODEL_METADATA_PATH, RF_MODEL_PATH


def save_model_artifacts(rf_pipeline: Any | None = None, kmeans_pipeline: Any | None = None, metadata: dict[str, Any] | None = None) -> None:
    """学習済みPipelineとメタデータをmodelsフォルダへ保存する。"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if rf_pipeline is not None:
        joblib.dump(rf_pipeline, RF_MODEL_PATH)
    if kmeans_pipeline is not None:
        joblib.dump(kmeans_pipeline, KMEANS_MODEL_PATH)
    payload = metadata or {}
    payload["saved_at"] = datetime.now().isoformat(timespec="seconds")
    MODEL_METADATA_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def model_file_exists(path: Path) -> bool:
    """モデルファイルが存在するか確認する。"""
    return path.exists()
