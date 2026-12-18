from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import PLAN_OPTIONS, REQUIRED_COLUMNS, TIME_OF_DAY_OPTIONS, WEEKDAYS


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_required_columns(df: pd.DataFrame) -> ValidationResult:
    """CSVが必要列を持っているか検証する。"""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        return ValidationResult(False, [f"必須列が不足しています: {', '.join(missing)}"])
    return ValidationResult(True)


def validate_record(record: dict[str, object], existing_df: pd.DataFrame | None = None) -> ValidationResult:
    """フォーム入力1件分を検証する。"""
    errors: list[str] = []
    warnings: list[str] = []

    required_keys = [key for key in REQUIRED_COLUMNS if key != "record_id"]
    for key in required_keys:
        if key != "memo" and (key not in record or record[key] in (None, "")):
            errors.append(f"{key} は必須項目です。")

    try:
        mood_score = int(record.get("mood_score", 0))
        if mood_score < 1 or mood_score > 5:
            errors.append("気分スコアは1〜5で入力してください。")
    except (TypeError, ValueError):
        errors.append("気分スコアは整数で入力してください。")

    sleep_hours = _as_float(record.get("sleep_hours"))
    screen_time_hours = _as_float(record.get("screen_time_hours"))
    study_hours = _as_float(record.get("study_hours"))

    if sleep_hours is None or sleep_hours < 0 or sleep_hours > 12:
        errors.append("睡眠時間は0〜12時間で入力してください。")
    elif sleep_hours == 0:
        warnings.append("睡眠時間が0時間です。入力内容を確認してください。")

    if screen_time_hours is None or screen_time_hours < 0 or screen_time_hours >= 24 or screen_time_hours > 16:
        errors.append("画面時間は0〜16時間で入力してください。")

    if study_hours is None or study_hours < 0 or study_hours > 12:
        errors.append("勉強時間は0〜12時間で入力してください。")

    if record.get("plan_achievement") not in PLAN_OPTIONS:
        errors.append("予定達成度の値が不正です。")
    if record.get("weekday") not in WEEKDAYS:
        errors.append("曜日の値が不正です。")
    if record.get("time_of_day") not in TIME_OF_DAY_OPTIONS:
        errors.append("時間帯の値が不正です。")

    memo = str(record.get("memo", ""))
    if len(memo) > 200:
        errors.append("メモは200文字以内で入力してください。")

    if existing_df is not None and not existing_df.empty and "record_datetime" in existing_df.columns:
        duplicate_rows = existing_df[existing_df["record_datetime"].astype(str) == str(record.get("record_datetime"))]
        if not duplicate_rows.empty:
            warnings.append("同じ日時の記録がすでにあります。完全重複でないか確認してください。")

    return ValidationResult(not errors, errors, warnings)


def _as_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
