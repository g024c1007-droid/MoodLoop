from __future__ import annotations

import pandas as pd
import streamlit as st

from src.kmeans_model import train_kmeans
from src.visualization import pca_scatter_figure


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("生活パターン分析")
    st.write("K-meansで似た生活状況の記録をグループ化し、クラスタごとの平均気分を確認します。")
    st.caption("クラスタ名は平均値から付けた開発者定義の説明ラベルです。PCAの軸は可視化用で、具体的な生活指標を表すものではありません。")

    result = train_kmeans(records)
    if not result.success:
        st.warning(result.message)
        return

    col1, col2 = st.columns(2)
    col1.metric("採用したクラスタ数", result.cluster_count)
    col2.metric("Silhouette Score", "-" if result.silhouette is None else f"{result.silhouette:.3f}")

    st.subheader("クラスタごとの特徴")
    if result.summary is not None:
        summary = result.summary.copy()
        for column in ["avg_mood", "low_mood_rate", "sleep_hours", "screen_time_hours", "study_hours", "went_out", "exercised", "met_someone"]:
            summary[column] = summary[column].round(3)
        st.dataframe(summary, use_container_width=True)

    st.subheader("PCAによるクラスタ散布図")
    if result.pca_points is not None:
        st.pyplot(pca_scatter_figure(result.pca_points))


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
