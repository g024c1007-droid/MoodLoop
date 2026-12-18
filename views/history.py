from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PERSONAL_DATA_PATH
from src.data_loader import delete_personal_records, empty_records, load_records, save_records
from src.visualization import mood_trend_figure, scatter_figure


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("記録履歴")
    if records.empty:
        st.info("表示できる記録がありません。")
        return

    filtered = records.copy()
    filtered["record_date"] = pd.to_datetime(filtered["record_datetime"], errors="coerce").dt.date

    min_date = filtered["record_date"].min()
    max_date = filtered["record_date"].max()
    col1, col2 = st.columns(2)
    date_range = col1.date_input("日付で絞り込み", value=(min_date, max_date))
    mood_range = col2.slider("気分スコアで絞り込み", 1, 5, (1, 5))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered[(filtered["record_date"] >= start_date) & (filtered["record_date"] <= end_date)]
    filtered = filtered[(filtered["mood_score"] >= mood_range[0]) & (filtered["mood_score"] <= mood_range[1])]

    st.dataframe(filtered.drop(columns=["record_date"]), use_container_width=True)
    st.download_button(
        "CSVダウンロード",
        data=filtered.drop(columns=["record_date"]).to_csv(index=False).encode("utf-8-sig"),
        file_name="moodloop_records.csv",
        mime="text/csv",
    )

    st.subheader("グラフ")
    st.pyplot(mood_trend_figure(filtered))
    col3, col4 = st.columns(2)
    col3.pyplot(scatter_figure(filtered, "sleep_hours", "睡眠時間"))
    col4.pyplot(scatter_figure(filtered, "screen_time_hours", "画面時間"))

    st.subheader("削除")
    if demo_mode:
        st.info("デモデータは削除できません。個人データを使用モードに切り替えると削除できます。")
        return

    personal_df = load_records(PERSONAL_DATA_PATH)
    delete_options = {
        f"{row.record_datetime} / 気分{row.mood_score} / {row.record_id}": str(row.record_id)
        for row in personal_df.itertuples()
    }
    selected = st.multiselect("削除する記録", list(delete_options.keys()))
    confirm_delete = st.checkbox("選択した記録を削除することを確認しました")
    if st.button("選択削除") and confirm_delete and selected:
        delete_personal_records([delete_options[item] for item in selected])
        st.success("選択した記録を削除しました。画面を再読み込みしてください。")

    confirm_all = st.checkbox("全件削除することを確認しました")
    if st.button("全件削除") and confirm_all:
        save_records(empty_records(), PERSONAL_DATA_PATH)
        st.success("個人記録を全件削除しました。画面を再読み込みしてください。")


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
