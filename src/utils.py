from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import LOW_MOOD_THRESHOLD, MIN_ML_RECORDS, MIN_REFERENCE_ANALYSIS_RECORDS


def add_low_mood_label(df: pd.DataFrame) -> pd.DataFrame:
    """気分スコアから低気分ラベルを追加する。"""
    result = df.copy()
    if "mood_score" in result.columns:
        result["is_low_mood"] = (result["mood_score"] <= LOW_MOOD_THRESHOLD).astype(int)
    return result


def format_percent(value: float | int | None) -> str:
    """割合をパーセント表記に変換する。"""
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100:.1f}%"


def analysis_status(record_count: int, demo_mode: bool) -> tuple[str, str]:
    """記録件数から分析可能状態を返す。"""
    if demo_mode:
        return "機械学習分析が可能", "デモモードでは合成データを使って最初から分析できます。"
    if record_count < MIN_REFERENCE_ANALYSIS_RECORDS:
        return "データ不足", "0〜29件は記録のみを推奨します。"
    if record_count < MIN_ML_RECORDS:
        return "参考分析", "30〜59件は傾向確認として利用できます。"
    return "機械学習分析が可能", "60件以上あるため、機械学習分析の参考度が上がります。"


def safe_mean(series: pd.Series) -> float | None:
    """空データでも安全に平均値を返す。"""
    if series.empty:
        return None
    return float(series.mean())


def bool_label(value: Any) -> str:
    """0/1を画面表示用の有無に変換する。"""
    return "あり" if int(value) == 1 else "なし"
