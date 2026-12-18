from __future__ import annotations

import pandas as pd
import streamlit as st

from src.kmeans_model import train_kmeans
from src.model_storage import save_model_artifacts
from src.random_forest_model import class_imbalance_message, train_random_forest


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("モデル評価")
    st.write("選択中のデータに対して、Random Forest分類モデルとK-meansクラスタリングを実行した結果です。")

    st.subheader("Random Forest")
    st.write("低気分を予測する教師あり学習モデルです。気分スコア、メモ、日時、行番号は特徴量に含めていません。")
    rf_result = train_random_forest(records)
    if not rf_result.success:
        st.warning(rf_result.message)
        if rf_result.class_counts:
            st.write("クラスごとの件数", rf_result.class_counts)
    else:
        col1, col2, col3, col4 = st.columns(4)
        metrics = rf_result.metrics or {}
        col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        col2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
        col3.metric("Recall", f"{metrics.get('recall', 0):.3f}")
        col4.metric("F1-score", f"{metrics.get('f1', 0):.3f}")
        st.metric("ROC-AUC", "-" if metrics.get("roc_auc") is None else f"{metrics['roc_auc']:.3f}")
        st.write(f"学習データ件数: {rf_result.train_count}件 / テストデータ件数: {rf_result.test_count}件")
        st.write("クラスごとの件数", rf_result.class_counts)
        imbalance_note = class_imbalance_message(rf_result.class_counts)
        if imbalance_note:
            st.warning(imbalance_note)
        st.write("混同行列（行: 実際, 列: 予測 / 0=通常, 1=低気分）")
        st.dataframe(pd.DataFrame(rf_result.confusion, index=["実際0", "実際1"], columns=["予測0", "予測1"]))

    st.subheader("K-means")
    st.write("生活状況を似た記録同士でまとめる教師なし学習モデルです。クラスタ作成には気分スコアを使いません。")
    kmeans_result = train_kmeans(records)
    if not kmeans_result.success:
        st.warning(kmeans_result.message)
    else:
        col5, col6 = st.columns(2)
        col5.metric("採用クラスタ数", kmeans_result.cluster_count)
        col6.metric("Silhouette Score", "-" if kmeans_result.silhouette is None else f"{kmeans_result.silhouette:.3f}")

    if rf_result.success or kmeans_result.success:
        save_model_artifacts(
            rf_pipeline=rf_result.pipeline if rf_result.success else None,
            kmeans_pipeline=kmeans_result.pipeline if kmeans_result.success else None,
            metadata={
                "mode": "demo" if demo_mode else "personal",
                "record_count": len(records),
                "random_forest_metrics": rf_result.metrics if rf_result.success else None,
                "kmeans_silhouette": kmeans_result.silhouette if kmeans_result.success else None,
            },
        )
        st.caption("最新の学習済みPipelineをmodelsフォルダに保存しました。")

    st.subheader("モデルの制限")
    st.write(
        "データ件数が少ない場合や片方のクラスしかない場合は学習できません。"
        "また、相関関係から因果関係を証明することはできません。"
    )


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
