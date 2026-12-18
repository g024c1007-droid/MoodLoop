from __future__ import annotations

import pandas as pd
import streamlit as st

from src.utils import add_low_mood_label, analysis_status, format_percent, safe_mean


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("MoodLoop")
    st.write("気分と生活状況の記録から、本人が気づきにくい生活パターンと気分の関連を確認するWebアプリです。")

    labeled = add_low_mood_label(records)
    avg_mood = safe_mean(pd.to_numeric(labeled.get("mood_score", pd.Series(dtype=float)), errors="coerce").dropna())
    low_rate = safe_mean(labeled.get("is_low_mood", pd.Series(dtype=float)))
    status, status_detail = analysis_status(len(records), demo_mode)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("記録件数", f"{len(records)}件")
    col2.metric("平均気分スコア", "-" if avg_mood is None else f"{avg_mood:.2f}")
    col3.metric("低気分記録の割合", format_percent(low_rate))
    col4.metric("分析可能状態", status)

    st.info(status_detail)
    st.warning("MoodLoopは医学的・心理的診断を行うものではありません。生活傾向を確認するための参考ツールです。")

    st.subheader("このアプリでできること")
    st.write(
        "Random Forestによる低気分予測、K-meansによる生活パターン分類、条件組み合わせ分析を使って、"
        "記録データ上の関連を可視化します。"
    )


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
