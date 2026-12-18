from __future__ import annotations

import pandas as pd
import streamlit as st


def render(records: pd.DataFrame, demo_mode: bool) -> None:
    st.title("アプリについて")
    st.write("MoodLoopは、気分と生活状況の記録をもとに、生活パターンと気分の関連を確認する学校提出用の機械学習Webアプリです。")

    st.subheader("制作目的")
    st.write("複数の生活条件と気分の関係を、感覚だけでなく機械学習と集計によって確認することです。")

    st.subheader("使用技術")
    st.write("Python、Streamlit、pandas、numpy、scikit-learn、matplotlib、joblib、pytest")

    st.subheader("使用モデル")
    st.write("Random Forest: 低気分かどうかを予測する教師あり学習。")
    st.write("K-means: 生活状況が似た記録を分類する教師なし学習。")

    st.subheader("操作方法")
    st.write("サイドバーで使用モードと画面を選択します。デモデータでは最初から分析でき、個人データでは入力した記録だけを使います。")

    st.subheader("注意事項")
    st.warning("MoodLoopは医学的・心理的診断を行いません。結果は生活傾向を確認するための参考値です。")

    st.subheader("参考資料")
    st.write("詳しくは references.md を確認してください。")


if __name__ == "__main__":
    from src.streamlit_shared import render_standalone_page

    render_standalone_page(render)
