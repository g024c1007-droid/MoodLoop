from __future__ import annotations

import streamlit as st

from views import about, cluster_analysis, history, home, model_evaluation, mood_analysis, prediction, record
from src.data_loader import ensure_data_files
from src.streamlit_shared import DATA_MODE_LABELS, render_data_mode_selector


PAGES = {
    "ホーム": home.render,
    "今日の記録": record.render,
    "記録履歴": history.render,
    "低気分予測": prediction.render,
    "気分傾向分析": mood_analysis.render,
    "生活パターン分析": cluster_analysis.render,
    "モデル評価": model_evaluation.render,
    "アプリについて": about.render,
}


def main() -> None:
    st.set_page_config(page_title="MoodLoop", layout="wide")
    ensure_data_files()

    st.sidebar.title("MoodLoop")
    data_mode, demo_mode, records = render_data_mode_selector()
    mode_label = DATA_MODE_LABELS[data_mode]

    st.sidebar.info(f"現在のモード: {mode_label}")
    page_name = st.sidebar.radio("画面", list(PAGES.keys()), index=0)

    st.caption(f"現在の使用モード: {mode_label} / 記録件数: {len(records)}件")
    PAGES[page_name](records, demo_mode)


if __name__ == "__main__":
    main()
