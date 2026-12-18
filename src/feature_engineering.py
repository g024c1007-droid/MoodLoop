from __future__ import annotations

import pandas as pd

from src.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES
from src.utils import add_low_mood_label


def prepare_model_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """学習に必要な列だけを整形し、低気分ラベルを追加する。"""
    if df.empty:
        return df.copy()

    result = add_low_mood_label(df)
    binary_features = ["went_out", "exercised", "met_someone"]
    text_categories = [column for column in CATEGORICAL_FEATURES if column not in binary_features]

    for column in NUMERIC_FEATURES + binary_features:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in text_categories:
        result[column] = result[column].astype(str)
    result["mood_score"] = pd.to_numeric(result["mood_score"], errors="coerce")
    result = result.dropna(subset=["mood_score"])
    return result


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """データリークを避けるため、明示した特徴量だけを返す。"""
    missing = [column for column in MODEL_FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"特徴量列が不足しています: {', '.join(missing)}")
    return df[MODEL_FEATURES].copy()


def get_target(df: pd.DataFrame) -> pd.Series:
    """低気分分類の目的変数を返す。"""
    if "is_low_mood" not in df.columns:
        df = add_low_mood_label(df)
    return df["is_low_mood"].astype(int)


def prediction_input_to_frame(values: dict[str, object]) -> pd.DataFrame:
    """予測フォームの入力値をモデル入力DataFrameに変換する。"""
    return pd.DataFrame([{column: values[column] for column in MODEL_FEATURES}])
