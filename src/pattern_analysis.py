from __future__ import annotations

from itertools import combinations

import pandas as pd

from src.config import MIN_COMBINATION_COUNT
from src.feature_engineering import prepare_model_dataframe


CONDITION_DEFINITIONS = {
    "睡眠6時間未満": lambda df: df["sleep_hours"] < 6,
    "画面時間4時間以上": lambda df: df["screen_time_hours"] >= 4,
    "外出なし": lambda df: df["went_out"] == 0,
    "運動なし": lambda df: df["exercised"] == 0,
    "人と会っていない": lambda df: df["met_someone"] == 0,
    "予定未達成": lambda df: df["plan_achievement"] == "未達成",
    "勉強時間0.5時間未満": lambda df: df["study_hours"] < 0.5,
}


def analyze_condition_combinations(df: pd.DataFrame, min_count: int = MIN_COMBINATION_COUNT) -> pd.DataFrame:
    """2条件・3条件の組み合わせごとに低気分傾向を集計する。"""
    model_df = prepare_model_dataframe(df)
    if model_df.empty:
        return pd.DataFrame()

    overall_mean = float(model_df["mood_score"].mean())
    condition_masks = {name: func(model_df) for name, func in CONDITION_DEFINITIONS.items()}
    rows: list[dict[str, object]] = []

    for size in (2, 3):
        for names in combinations(condition_masks.keys(), size):
            mask = condition_masks[names[0]].copy()
            for name in names[1:]:
                mask = mask & condition_masks[name]
            subset = model_df[mask]
            if len(subset) < min_count:
                continue
            avg_mood = float(subset["mood_score"].mean())
            rows.append(
                {
                    "conditions": " + ".join(names),
                    "condition_count": size,
                    "count": int(len(subset)),
                    "avg_mood": avg_mood,
                    "low_mood_rate": float(subset["is_low_mood"].mean()),
                    "difference_from_overall": avg_mood - overall_mean,
                    "overall_avg_mood": overall_mean,
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["avg_mood", "count"], ascending=[True, False]).reset_index(drop=True)
