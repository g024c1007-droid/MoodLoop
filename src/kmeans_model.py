from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE
from src.feature_engineering import get_feature_matrix, prepare_model_dataframe


@dataclass
class KMeansResult:
    success: bool
    message: str
    pipeline: Pipeline | None = None
    labels: np.ndarray | None = None
    cluster_count: int | None = None
    silhouette: float | None = None
    summary: pd.DataFrame | None = None
    pca_points: pd.DataFrame | None = None


def build_kmeans_preprocessor() -> ColumnTransformer:
    """K-means用の標準化込み前処理を作成する。"""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def train_kmeans(df: pd.DataFrame) -> KMeansResult:
    """生活状況をK-meansでクラスタリングする。"""
    model_df = prepare_model_dataframe(df)
    if len(model_df) < 10:
        return KMeansResult(False, "クラスタリングに必要なデータ件数が不足しています。最低10件以上を用意してください。")

    X = get_feature_matrix(model_df)
    preprocessor = build_kmeans_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    best_k: int | None = None
    best_score: float | None = None
    upper_k = min(5, len(model_df) - 1)
    for k in range(2, upper_k + 1):
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X_processed)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(X_processed, labels))
        if best_score is None or score > best_score:
            best_score = score
            best_k = k

    if best_k is None:
        best_k = 3 if len(model_df) >= 3 else 2

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_processed)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("kmeans", kmeans)])

    clustered = model_df.copy()
    clustered["cluster"] = labels
    summary = summarize_clusters(clustered)
    pca_points = make_pca_points(X_processed, labels, clustered["mood_score"])
    return KMeansResult(
        True,
        "クラスタリングが完了しました。",
        pipeline=pipeline,
        labels=labels,
        cluster_count=best_k,
        silhouette=best_score,
        summary=summary,
        pca_points=pca_points,
    )


def summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """クラスタごとの生活項目と気分を集計する。"""
    summary = (
        df.groupby("cluster")
        .agg(
            count=("cluster", "size"),
            avg_mood=("mood_score", "mean"),
            low_mood_rate=("is_low_mood", "mean"),
            sleep_hours=("sleep_hours", "mean"),
            screen_time_hours=("screen_time_hours", "mean"),
            study_hours=("study_hours", "mean"),
            went_out=("went_out", "mean"),
            exercised=("exercised", "mean"),
            met_someone=("met_someone", "mean"),
        )
        .reset_index()
    )
    summary["cluster_label"] = summary.apply(cluster_label, axis=1)
    return summary


def cluster_label(row: pd.Series) -> str:
    """平均値から開発者定義の説明ラベルを付ける。"""
    if row["sleep_hours"] < 6 and row["screen_time_hours"] >= 4.5:
        return "睡眠不足・長時間画面型"
    if row["went_out"] >= 0.65 and row["exercised"] >= 0.45:
        return "外出・活動型"
    if row["study_hours"] >= 3.0:
        return "学習集中型"
    if row["met_someone"] < 0.4 and row["went_out"] < 0.45:
        return "屋内・少交流型"
    return "平均生活型"


def make_pca_points(X_processed: np.ndarray, labels: np.ndarray, mood_scores: pd.Series) -> pd.DataFrame:
    """可視化専用にPCAで2次元へ圧縮する。"""
    if X_processed.shape[0] < 2:
        return pd.DataFrame()
    points = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_processed)
    return pd.DataFrame(
        {
            "PC1": points[:, 0],
            "PC2": points[:, 1],
            "cluster": labels,
            "mood_score": mood_scores.to_numpy(),
        }
    )
