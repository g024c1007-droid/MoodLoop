from __future__ import annotations

from datetime import datetime, timedelta
from uuid import uuid4

import numpy as np
import pandas as pd

from src.config import DEMO_RECORD_COUNT, RANDOM_STATE, TIME_OF_DAY_OPTIONS, WEEKDAYS


def generate_demo_data(record_count: int = DEMO_RECORD_COUNT) -> pd.DataFrame:
    """再現可能な合成デモデータを生成する。"""
    rng = np.random.default_rng(RANDOM_STATE)
    start_datetime = datetime.now().replace(hour=8, minute=0, second=0, microsecond=0) - timedelta(days=record_count)
    rows: list[dict[str, object]] = []

    for index in range(record_count):
        record_dt = start_datetime + timedelta(days=index, hours=int(rng.integers(0, 14)))
        sleep_hours = float(np.clip(rng.normal(6.8, 1.25), 3.0, 10.0))
        screen_time = float(np.clip(rng.normal(4.2, 1.8), 0.5, 10.0))
        study_hours = float(np.clip(rng.gamma(2.0, 1.0), 0.0, 6.0))
        went_out = int(rng.random() < 0.62)
        exercised = int(rng.random() < (0.42 + 0.12 * went_out))
        met_someone = int(rng.random() < (0.52 + 0.12 * went_out))
        weekday = WEEKDAYS[(record_dt.weekday() + 1) % 7]
        time_of_day = str(rng.choice(TIME_OF_DAY_OPTIONS, p=[0.25, 0.28, 0.25, 0.22]))

        score = 3.2
        score += 0.35 * (sleep_hours - 6.5)
        score -= 0.16 * max(screen_time - 4.0, 0)
        score += 0.22 * exercised
        score += 0.18 * went_out
        score += 0.15 * met_someone
        score += 0.08 * min(study_hours, 4)
        score += rng.normal(0, 0.75)

        if sleep_hours < 5.5 and screen_time >= 5.0 and went_out == 0:
            score -= 0.55
        if exercised == 0 and met_someone == 0:
            score -= 0.25

        mood_score = int(np.clip(np.rint(score), 1, 5))
        plan_achievement = _choose_plan_achievement(rng, sleep_hours, screen_time, study_hours, exercised)

        rows.append(
            {
                "record_id": str(uuid4()),
                "record_datetime": record_dt.isoformat(timespec="minutes"),
                "mood_score": mood_score,
                "sleep_hours": round(sleep_hours, 1),
                "screen_time_hours": round(screen_time, 1),
                "study_hours": round(study_hours, 1),
                "went_out": went_out,
                "exercised": exercised,
                "met_someone": met_someone,
                "plan_achievement": plan_achievement,
                "weekday": weekday,
                "time_of_day": time_of_day,
                "memo": "デモ用の合成データ",
            }
        )

    return pd.DataFrame(rows)


def _choose_plan_achievement(
    rng: np.random.Generator,
    sleep_hours: float,
    screen_time: float,
    study_hours: float,
    exercised: int,
) -> str:
    """気分スコアを使わず、生活条件から予定達成度を確率的に作る。"""
    completion_score = 0.0
    completion_score += 0.5 if sleep_hours >= 6.0 else -0.3
    completion_score += 0.4 if study_hours >= 2.0 else -0.2
    completion_score += 0.2 if exercised == 1 else 0.0
    completion_score -= 0.35 if screen_time >= 6.0 else 0.0

    if completion_score >= 0.7:
        probabilities = [0.12, 0.38, 0.50]
    elif completion_score >= 0.1:
        probabilities = [0.24, 0.50, 0.26]
    else:
        probabilities = [0.42, 0.42, 0.16]
    return str(rng.choice(["未達成", "一部達成", "達成"], p=probabilities))
