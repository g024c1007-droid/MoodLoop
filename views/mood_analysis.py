from __future__ import annotations

import pandas as pd
import streamlit as st

from src.pattern_analysis import analyze_condition_combinations
from src.random_forest_model import feature_importance, train_random_forest
from src.visualization import bar_figure


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("気分傾向分析")
    st.write("特徴量重要度と条件組み合わせから、記録データ上の関連を確認します。因果関係を断定するものではありません。")

    result = train_random_forest(records)
    st.subheader("モデルが予測時に重視した特徴")
    if not result.success or result.pipeline is None:
        st.warning(result.message)
    else:
        importance_df = feature_importance(result.pipeline, top_n=10)
        st.dataframe(importance_df, use_container_width=True)
        st.pyplot(bar_figure(importance_df.sort_values("importance"), "importance", "feature", "特徴量重要度"))
        st.caption("特徴量重要度は、原因ではなくモデルが予測時に相対的に重視した特徴を示します。")

    st.subheader("条件組み合わせ分析")
    combinations_df = analyze_condition_combinations(records)
    if combinations_df.empty:
        st.info("表示条件を満たす組み合わせがありません。該当件数5件以上の組み合わせだけを表示します。")
    else:
        display_df = combinations_df.copy()
        display_df["low_mood_rate"] = (display_df["low_mood_rate"] * 100).round(1)
        display_df["avg_mood"] = display_df["avg_mood"].round(2)
        display_df["difference_from_overall"] = display_df["difference_from_overall"].round(2)
        st.dataframe(display_df.head(20), use_container_width=True)
        top = display_df.iloc[0]
        st.info(
            f"例: {top['conditions']} / 該当件数 {top['count']}件 / 平均気分 {top['avg_mood']} / "
            f"低気分割合 {top['low_mood_rate']}%。これは記録データ上の関連です。"
        )

    st.subheader("生活項目の平均")
    numeric_summary = records[["sleep_hours", "screen_time_hours", "study_hours", "mood_score"]].mean(numeric_only=True).reset_index()
    numeric_summary.columns = ["item", "average"]
    st.pyplot(bar_figure(numeric_summary, "average", "item", "平均値"))


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
