from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DEMO_DATA_PATH = DATA_DIR / "demo_mood_records.csv"
PERSONAL_DATA_PATH = DATA_DIR / "personal_mood_records.csv"
RF_MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
KMEANS_MODEL_PATH = MODEL_DIR / "kmeans_pipeline.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

RANDOM_STATE = 42
DEMO_RECORD_COUNT = 300
LOW_MOOD_THRESHOLD = 2
MIN_REFERENCE_ANALYSIS_RECORDS = 30
MIN_ML_RECORDS = 60
MIN_COMBINATION_COUNT = 5

REQUIRED_COLUMNS = [
    "record_id",
    "record_datetime",
    "mood_score",
    "sleep_hours",
    "screen_time_hours",
    "study_hours",
    "went_out",
    "exercised",
    "met_someone",
    "plan_achievement",
    "weekday",
    "time_of_day",
    "memo",
]

NUMERIC_FEATURES = ["sleep_hours", "screen_time_hours", "study_hours"]
CATEGORICAL_FEATURES = [
    "went_out",
    "exercised",
    "met_someone",
    "plan_achievement",
    "weekday",
    "time_of_day",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

WEEKDAYS = ["日", "月", "火", "水", "木", "金", "土"]
TIME_OF_DAY_OPTIONS = ["朝", "昼", "夕方", "夜"]
PLAN_OPTIONS = ["未達成", "一部達成", "達成"]
