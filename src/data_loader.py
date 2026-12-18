from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.config import DATA_DIR, DEMO_DATA_PATH, PERSONAL_DATA_PATH, REQUIRED_COLUMNS
from src.data_validator import validate_required_columns
from src.demo_data_generator import generate_demo_data


def ensure_data_files() -> None:
    """データフォルダとCSVを起動時に用意する。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DEMO_DATA_PATH.exists():
        generate_demo_data().to_csv(DEMO_DATA_PATH, index=False, encoding="utf-8-sig")
    if not PERSONAL_DATA_PATH.exists():
        empty_records().to_csv(PERSONAL_DATA_PATH, index=False, encoding="utf-8-sig")


def empty_records() -> pd.DataFrame:
    """必要列だけを持つ空DataFrameを返す。"""
    return pd.DataFrame(columns=REQUIRED_COLUMNS)


def load_records(path: Path) -> pd.DataFrame:
    """CSVを読み込み、壊れた場合でも空データとして扱う。"""
    ensure_data_files()
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return empty_records()

    validation = validate_required_columns(df)
    if not validation.is_valid:
        fixed = empty_records()
        for column in df.columns:
            if column in fixed.columns:
                fixed[column] = df[column]
        return fixed
    return normalize_records(df)


def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    """CSVから読んだ値をアプリで扱いやすい型に整える。"""
    if df.empty:
        return empty_records()

    result = df.copy()
    for column in REQUIRED_COLUMNS:
        if column not in result.columns:
            result[column] = ""

    result = result[REQUIRED_COLUMNS]
    numeric_columns = ["mood_score", "sleep_hours", "screen_time_hours", "study_hours", "went_out", "exercised", "met_someone"]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["record_datetime"] = pd.to_datetime(result["record_datetime"], errors="coerce")
    result = result.dropna(subset=["record_datetime"])
    result["record_datetime"] = result["record_datetime"].dt.strftime("%Y-%m-%dT%H:%M")
    result["memo"] = result["memo"].fillna("").astype(str)
    return result


def save_records(df: pd.DataFrame, path: Path = PERSONAL_DATA_PATH) -> None:
    """個人記録CSVを保存する。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    normalize_records(df).to_csv(path, index=False, encoding="utf-8-sig")


def append_personal_record(record: dict[str, object]) -> None:
    """フォームから入力された個人記録をCSVへ追記する。"""
    df = load_records(PERSONAL_DATA_PATH)
    new_record = {column: record.get(column, "") for column in REQUIRED_COLUMNS}
    new_record["record_id"] = str(record.get("record_id") or uuid4())
    updated = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
    save_records(updated, PERSONAL_DATA_PATH)


def delete_personal_records(record_ids: list[str]) -> None:
    """指定したrecord_idの個人記録を削除する。"""
    df = load_records(PERSONAL_DATA_PATH)
    if df.empty:
        return
    updated = df[~df["record_id"].astype(str).isin(record_ids)]
    save_records(updated, PERSONAL_DATA_PATH)
