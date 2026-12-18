from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import streamlit as st

from src.config import PERSONAL_DATA_PATH, PLAN_OPTIONS, TIME_OF_DAY_OPTIONS, WEEKDAYS
from src.data_loader import append_personal_record, load_records
from src.data_validator import validate_record


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("今日の記録")
    st.write("気分スコアと生活状況を入力します。保存先は個人記録CSVです。")
    if demo_mode:
        st.info("現在はデモモードです。この画面で保存する記録はデモデータではなく個人記録に追加されます。")

    now = datetime.now().replace(second=0, microsecond=0)
    with st.form("record_form"):
        col1, col2 = st.columns(2)
        record_date = col1.date_input("記録日", value=now.date())
        record_time = col2.time_input("記録時刻", value=time(now.hour, now.minute))
        record_datetime = datetime.combine(record_date, record_time)

        mood_score = st.slider("気分スコア", 1, 5, 3)
        col3, col4, col5 = st.columns(3)
        sleep_hours = col3.number_input("睡眠時間", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
        screen_time_hours = col4.number_input("画面時間", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
        study_hours = col5.number_input("勉強時間", min_value=0.0, max_value=12.0, value=2.0, step=0.5)

        col6, col7, col8 = st.columns(3)
        went_out = int(col6.radio("外出", ["あり", "なし"], horizontal=True) == "あり")
        exercised = int(col7.radio("運動", ["あり", "なし"], horizontal=True) == "あり")
        met_someone = int(col8.radio("人と会った", ["はい", "いいえ"], horizontal=True) == "はい")

        col9, col10, col11 = st.columns(3)
        plan_achievement = col9.selectbox("予定達成度", PLAN_OPTIONS, index=1)
        weekday = col10.selectbox("曜日", WEEKDAYS, index=(record_datetime.weekday() + 1) % 7)
        time_of_day = col11.selectbox("時間帯", TIME_OF_DAY_OPTIONS, index=1)
        memo = st.text_area("メモ", max_chars=200, placeholder="任意。機械学習の特徴量には使用しません。")

        submitted = st.form_submit_button("保存")

    if submitted:
        record = {
            "record_datetime": record_datetime.isoformat(timespec="minutes"),
            "mood_score": mood_score,
            "sleep_hours": sleep_hours,
            "screen_time_hours": screen_time_hours,
            "study_hours": study_hours,
            "went_out": went_out,
            "exercised": exercised,
            "met_someone": met_someone,
            "plan_achievement": plan_achievement,
            "weekday": weekday,
            "time_of_day": time_of_day,
            "memo": memo,
        }
        personal_df = load_records(PERSONAL_DATA_PATH)
        validation = validate_record(record, personal_df)
        for warning in validation.warnings:
            st.warning(warning)
        if not validation.is_valid:
            for error in validation.errors:
                st.error(error)
            return
        append_personal_record(record)
        st.success("記録を保存しました。")


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
