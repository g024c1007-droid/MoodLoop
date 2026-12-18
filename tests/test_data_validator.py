import pandas as pd

from src.config import REQUIRED_COLUMNS
from src.data_loader import empty_records
from src.data_validator import validate_record, validate_required_columns


def valid_record() -> dict[str, object]:
    return {
        "record_datetime": "2026-07-30T08:00",
        "mood_score": 3,
        "sleep_hours": 7.0,
        "screen_time_hours": 4.0,
        "study_hours": 2.0,
        "went_out": 1,
        "exercised": 1,
        "met_someone": 1,
        "plan_achievement": "一部達成",
        "weekday": "木",
        "time_of_day": "朝",
        "memo": "",
    }


def test_mood_score_out_of_range_is_error():
    record = valid_record()
    record["mood_score"] = 6
    result = validate_record(record)
    assert not result.is_valid


def test_negative_sleep_hours_is_error():
    record = valid_record()
    record["sleep_hours"] = -1
    result = validate_record(record)
    assert not result.is_valid


def test_invalid_screen_time_is_error():
    record = valid_record()
    record["screen_time_hours"] = 24
    result = validate_record(record)
    assert not result.is_valid


def test_required_column_shortage_is_detected():
    df = pd.DataFrame(columns=[column for column in REQUIRED_COLUMNS if column != "memo"])
    result = validate_required_columns(df)
    assert not result.is_valid


def test_empty_data_can_be_created():
    df = empty_records()
    assert df.empty
    assert list(df.columns) == REQUIRED_COLUMNS
