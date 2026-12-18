from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from src.config import DEMO_DATA_PATH, PERSONAL_DATA_PATH
from src.data_loader import ensure_data_files, load_records


DATA_MODE_KEY = "data_mode"
DATA_MODE_LABELS = {
    "demo": "デモデータを使用",
    "personal": "個人データを使用",
}


def ensure_data_mode_state() -> None:
    """初回だけデータモードをデモに初期化する。"""
    if DATA_MODE_KEY not in st.session_state:
        st.session_state[DATA_MODE_KEY] = "demo"


def render_data_mode_selector() -> tuple[str, bool, pd.DataFrame]:
    """全ページ共通のデータモード選択とデータ読み込みを行う。"""
    ensure_data_mode_state()
    st.sidebar.radio(
        "使用モード",
        options=list(DATA_MODE_LABELS.keys()),
        format_func=lambda value: DATA_MODE_LABELS[value],
        key=DATA_MODE_KEY,
    )
    data_mode = st.session_state[DATA_MODE_KEY]
    demo_mode = data_mode == "demo"
    data_path = DEMO_DATA_PATH if demo_mode else PERSONAL_DATA_PATH
    records = load_records(data_path)
    return data_mode, demo_mode, records


def render_standalone_page(render_func: Callable[[pd.DataFrame, bool], None]) -> None:
    """Streamlitのpagesフォルダから直接開かれた時の共通起動処理。"""
    ensure_data_files()
    data_mode, demo_mode, records = render_data_mode_selector()
    mode_label = DATA_MODE_LABELS[data_mode]
    st.sidebar.info(f"現在のモード: {mode_label}")
    st.caption(f"現在の使用モード: {mode_label} / 記録件数: {len(records)}件")
    render_func(records, demo_mode)
