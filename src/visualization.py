from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd


JAPANESE_FONT_CANDIDATES = [
    "Yu Gothic",
    "Yu Gothic UI",
    "Meiryo",
    "MS Gothic",
    "MS PGothic",
    "BIZ UDGothic",
    "BIZ UDPGothic",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
]

ENGLISH_LABELS = {
    "表示できる記録がありません": "No records to display",
    "表示できるデータがありません": "No data to display",
    "PCAで表示できるデータがありません": "No PCA data to display",
    "日付": "Date",
    "平均気分スコア": "Average mood score",
    "睡眠時間": "Sleep hours",
    "画面時間": "Screen time",
    "気分スコア": "Mood score",
    "特徴量重要度": "Feature importance",
    "平均値": "Average",
    "PCA軸1": "PCA axis 1",
    "PCA軸2": "PCA axis 2",
}


def detect_japanese_font() -> str | None:
    """Windowsなどで利用可能な日本語フォント名を安全に検出する。"""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in JAPANESE_FONT_CANDIDATES:
        if candidate in available_fonts:
            return candidate
    return None


def configure_matplotlib_font() -> bool:
    """日本語フォントを設定し、使えない場合は英語表示へフォールバックする。"""
    font_name = detect_japanese_font()
    if font_name is None:
        return False
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    return True


JAPANESE_FONT_AVAILABLE = configure_matplotlib_font()


def chart_text(text: str) -> str:
    """日本語フォントがない環境では英語ラベルに切り替える。"""
    if JAPANESE_FONT_AVAILABLE:
        return text
    return ENGLISH_LABELS.get(text, text)


def mood_trend_figure(df: pd.DataFrame):
    """平均気分の推移グラフを作成する。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    if df.empty:
        ax.text(0.5, 0.5, chart_text("表示できる記録がありません"), ha="center", va="center")
        ax.axis("off")
        return fig
    plot_df = df.copy()
    plot_df["date"] = pd.to_datetime(plot_df["record_datetime"], errors="coerce").dt.date
    trend = plot_df.groupby("date")["mood_score"].mean()
    ax.plot(trend.index, trend.values, marker="o", color="#2563eb")
    ax.set_ylim(1, 5)
    ax.set_xlabel(chart_text("日付"))
    ax.set_ylabel(chart_text("平均気分スコア"))
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return fig


def scatter_figure(df: pd.DataFrame, x_column: str, x_label: str):
    """生活指標と気分の散布図を作成する。"""
    fig, ax = plt.subplots(figsize=(7, 4))
    if df.empty:
        ax.text(0.5, 0.5, chart_text("表示できる記録がありません"), ha="center", va="center")
        ax.axis("off")
        return fig
    ax.scatter(df[x_column], df["mood_score"], alpha=0.7, color="#0f766e")
    ax.set_xlabel(chart_text(x_label))
    ax.set_ylabel(chart_text("気分スコア"))
    ax.set_ylim(0.7, 5.3)
    ax.grid(alpha=0.3)
    return fig


def bar_figure(df: pd.DataFrame, x_column: str, y_column: str, title: str):
    """棒グラフを作成する。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    if df.empty:
        ax.text(0.5, 0.5, chart_text("表示できるデータがありません"), ha="center", va="center")
        ax.axis("off")
        return fig
    ax.barh(df[y_column].astype(str), df[x_column], color="#7c3aed")
    ax.set_title(chart_text(title))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    return fig


def pca_scatter_figure(points: pd.DataFrame):
    """PCA可視化用散布図を作成する。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    if points.empty:
        ax.text(0.5, 0.5, chart_text("PCAで表示できるデータがありません"), ha="center", va="center")
        ax.axis("off")
        return fig
    scatter = ax.scatter(points["PC1"], points["PC2"], c=points["cluster"], cmap="tab10", alpha=0.75)
    ax.set_xlabel(chart_text("PCA軸1"))
    ax.set_ylabel(chart_text("PCA軸2"))
    ax.grid(alpha=0.25)
    ax.legend(*scatter.legend_elements(), title="cluster")
    return fig
