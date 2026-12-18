import pandas as pd

from src.demo_data_generator import generate_demo_data
from src.feature_engineering import get_feature_matrix, prepare_model_dataframe
from src.random_forest_model import build_random_forest_pipeline


def test_mood_score_is_not_prediction_feature():
    df = prepare_model_dataframe(generate_demo_data(30))
    X = get_feature_matrix(df)
    assert "mood_score" not in X.columns
    assert "is_low_mood" not in X.columns


def test_memo_is_not_prediction_feature():
    df = prepare_model_dataframe(generate_demo_data(30))
    X = get_feature_matrix(df)
    assert "memo" not in X.columns


def test_categorical_values_can_be_transformed():
    df = prepare_model_dataframe(generate_demo_data(60))
    X = get_feature_matrix(df)
    pipeline = build_random_forest_pipeline()
    transformed = pipeline.named_steps["preprocessor"].fit_transform(X)
    assert transformed.shape[0] == len(X)
