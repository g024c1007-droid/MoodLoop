from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PLAN_OPTIONS, TIME_OF_DAY_OPTIONS, WEEKDAYS
from src.feature_engineering import prediction_input_to_frame
from src.random_forest_model import predict_low_mood, prediction_result_message, train_random_forest


PREDICTION_DISPLAY_COLUMNS = {
    "sleep_hours": "睡眠時間",
    "screen_time_hours": "画面時間",
    "study_hours": "勉強時間",
    "went_out": "外出",
    "exercised": "運動",
    "met_someone": "人と会った",
    "plan_achievement": "予定達成度",
    "weekday": "曜日",
    "time_of_day": "時間帯",
}


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("低気分予測")
    st.write("選択中のデータでRandom Forestを学習し、現在の生活状況からモデル上の低気分確率を予測します。")
    st.warning("この結果は医学的・心理的な診断ではありません。記録データ上の傾向を示す参考値です。")

    result = train_random_forest(records)
    if not result.success or result.pipeline is None:
        st.warning(result.message)
        return

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        sleep_hours = col1.number_input("睡眠時間", min_value=0.0, max_value=12.0, value=6.5, step=0.5)
        screen_time_hours = col2.number_input("画面時間", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
        study_hours = col3.number_input("勉強時間", min_value=0.0, max_value=12.0, value=2.0, step=0.5)

        col4, col5, col6 = st.columns(3)
        went_out = int(col4.radio("外出", ["あり", "なし"], horizontal=True) == "あり")
        exercised = int(col5.radio("運動", ["あり", "なし"], horizontal=True) == "あり")
        met_someone = int(col6.radio("人と会った", ["はい", "いいえ"], horizontal=True) == "はい")

        col7, col8, col9 = st.columns(3)
        plan_achievement = col7.selectbox("予定達成度", PLAN_OPTIONS, index=1)
        weekday = col8.selectbox("曜日", WEEKDAYS, index=1)
        time_of_day = col9.selectbox("時間帯", TIME_OF_DAY_OPTIONS, index=1)
        submitted = st.form_submit_button("予測する")

    if submitted:
        values = {
            "sleep_hours": sleep_hours,
            "screen_time_hours": screen_time_hours,
            "study_hours": study_hours,
            "went_out": went_out,
            "exercised": exercised,
            "met_someone": met_someone,
            "plan_achievement": plan_achievement,
            "weekday": weekday,
            "time_of_day": time_of_day,
        }
        prediction = predict_low_mood(result.pipeline, prediction_input_to_frame(values))
        probability = float(prediction["probability"])
        st.metric("低気分ではない可能性", f"{(1 - probability) * 100:.0f}%")
        st.metric("低気分になる可能性", f"{probability * 100:.0f}%")
        st.metric("リスクレベル", str(prediction["risk_level"]))
        st.write("予測結果:", prediction_result_message(int(prediction["prediction"])))
        st.write("入力条件")
        display_values = pd.DataFrame([values]).rename(columns=PREDICTION_DISPLAY_COLUMNS)
        st.dataframe(display_values, use_container_width=True)
        st.info("この結果は、記録データ上の傾向を示す参考値です。医療・心理的な診断結果ではありません。")


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
