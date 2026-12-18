from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE
from src.feature_engineering import get_feature_matrix, get_target, prepare_model_dataframe


@dataclass
class RandomForestResult:
    success: bool
    message: str
    pipeline: Pipeline | None = None
    metrics: dict[str, float | None] | None = None
    confusion: np.ndarray | None = None
    class_counts: dict[int, int] | None = None
    train_count: int = 0
    test_count: int = 0


def build_random_forest_pipeline() -> Pipeline:
    """前処理とRandom ForestをまとめたPipelineを作成する。"""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_random_forest(df: pd.DataFrame) -> RandomForestResult:
    """低気分予測モデルを学習し、評価指標を返す。"""
    model_df = prepare_model_dataframe(df)
    if len(model_df) < 10:
        return RandomForestResult(False, "学習に必要なデータ件数が不足しています。最低10件以上を用意してください。")

    X = get_feature_matrix(model_df)
    y = get_target(model_df)
    class_counts = y.value_counts().sort_index().to_dict()
    if y.nunique() < 2:
        return RandomForestResult(False, "低気分と通常の両方の記録がないため、分類モデルを学習できません。", class_counts=class_counts)
    if y.value_counts().min() < 2:
        return RandomForestResult(False, "片方のクラスが少なすぎるため、評価用データに分割できません。", class_counts=class_counts)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    pipeline = build_random_forest_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": None,
    }

    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        proba = pipeline.predict_proba(X_test)
        if proba.shape[1] == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_test, proba[:, 1]))

    return RandomForestResult(
        True,
        "学習が完了しました。",
        pipeline=pipeline,
        metrics=metrics,
        confusion=confusion_matrix(y_test, y_pred, labels=[0, 1]),
        class_counts={int(key): int(value) for key, value in class_counts.items()},
        train_count=len(X_train),
        test_count=len(X_test),
    )


def predict_low_mood(pipeline: Pipeline, values: pd.DataFrame) -> dict[str, float | int | str]:
    """現在の生活状況から低気分確率を予測する。"""
    prediction = int(pipeline.predict(values)[0])
    probability = 0.0
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        proba = pipeline.predict_proba(values)
        class_labels = list(pipeline.named_steps["classifier"].classes_)
        if 1 in class_labels:
            probability = float(proba[0, class_labels.index(1)])
    return {
        "prediction": prediction,
        "probability": probability,
        "risk_level": risk_level(probability),
    }


def prediction_result_message(prediction: int) -> str:
    """画面表示用に予測クラスを断定しない日本語へ変換する。"""
    if prediction == 1:
        return "低気分になる可能性があると予測されました"
    return "低気分になる可能性は低いと予測されました"


def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "低"
    if probability < 0.60:
        return "中"
    return "高"


def class_imbalance_message(class_counts: dict[int, int] | None, threshold: float = 0.2) -> str | None:
    """クラス不均衡が強い場合の注意文を返す。"""
    if not class_counts or len(class_counts) < 2:
        return None
    total = sum(class_counts.values())
    if total == 0:
        return None
    minority_rate = min(class_counts.values()) / total
    if minority_rate < threshold:
        return (
            f"低気分/通常のクラス比に偏りがあります。少数クラスの割合は{minority_rate * 100:.1f}%です。"
            "AccuracyだけでなくPrecision、Recall、F1-score、混同行列を確認してください。"
        )
    return None


def feature_importance(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """OneHotEncoder後の特徴量名と重要度を取得する。"""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out(MODEL_FEATURES)
    importances = classifier.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
