"""
visualization.py
Plotly chart generators: line, bar, histogram, and anomaly plots.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import List


# ── Shared theme ───────────────────────────────────────────────────────────────
THEME = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(13,13,26,0.8)",
    "font_color": "#cccccc",
    "gridcolor": "#2a2a4a",
    "primary": "#00d4ff",
    "accent": "#7b2ff7",
}


def _apply_dark_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=THEME["paper_bgcolor"],
        plot_bgcolor=THEME["plot_bgcolor"],
        font=dict(color=THEME["font_color"], family="DM Sans"),
        xaxis=dict(gridcolor=THEME["gridcolor"], zerolinecolor=THEME["gridcolor"]),
        yaxis=dict(gridcolor=THEME["gridcolor"], zerolinecolor=THEME["gridcolor"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_line_chart(df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Line chart for time-series or sequential data."""
    # Sort by x if it looks like a date/time
    plot_df = df[[x_col, y_col]].dropna().copy()
    try:
        plot_df[x_col] = pd.to_datetime(plot_df[x_col])
        plot_df = plot_df.sort_values(x_col)
    except Exception:
        pass

    fig = px.line(
        plot_df, x=x_col, y=y_col,
        title=f"{y_col} over {x_col}",
        color_discrete_sequence=[THEME["primary"]],
    )
    fig.update_traces(line=dict(width=2.5))
    return _apply_dark_theme(fig)


def plot_bar_chart(df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Bar chart aggregated by x_col (mean of y_col per group)."""
    plot_df = (
        df[[x_col, y_col]].dropna()
        .groupby(x_col, as_index=False)[y_col]
        .mean()
        .sort_values(y_col, ascending=False)
        .head(30)  # Cap at 30 categories for readability
    )

    fig = px.bar(
        plot_df, x=x_col, y=y_col,
        title=f"Average {y_col} by {x_col}",
        color=y_col,
        color_continuous_scale=["#7b2ff7", "#00d4ff"],
    )
    return _apply_dark_theme(fig)


def plot_histogram(df: pd.DataFrame, col: str, bins: int = 30) -> go.Figure:
    """Histogram of a numeric column."""
    series = df[col].dropna()

    fig = px.histogram(
        series, x=col,
        nbins=bins,
        title=f"Distribution of {col}",
        color_discrete_sequence=[THEME["accent"]],
    )
    fig.update_traces(
        marker=dict(
            color=THEME["accent"],
            line=dict(color=THEME["primary"], width=0.8),
            opacity=0.85,
        )
    )
    return _apply_dark_theme(fig)


def plot_anomaly_chart(df: pd.DataFrame, col: str, anomaly_indices: List[int]) -> go.Figure:
    """Scatter plot highlighting anomalous points."""
    series = df[col].reset_index(drop=True)
    is_anomaly = series.index.isin(anomaly_indices)

    fig = go.Figure()

    # Normal points
    fig.add_trace(go.Scatter(
        x=series[~is_anomaly].index,
        y=series[~is_anomaly].values,
        mode="markers",
        name="Normal",
        marker=dict(color=THEME["primary"], size=6, opacity=0.7),
    ))

    # Anomalous points
    fig.add_trace(go.Scatter(
        x=series[is_anomaly].index,
        y=series[is_anomaly].values,
        mode="markers",
        name="Anomaly",
        marker=dict(color="#ff4444", size=10, symbol="x", line=dict(width=2, color="#ff0000")),
    ))

    fig.update_layout(title=f"Anomaly Detection — {col}")
    return _apply_dark_theme(fig)


def get_chart_explanation(df: pd.DataFrame, x_col: str, y_col: str, chart_desc: str) -> str:
    """
    Generate a rule-based explanation of the chart without needing an LLM.
    Falls back to llm_helper if API key is available.
    """
    from llm_helper import explain_chart_with_llm

    # Try LLM first
    llm_explanation = explain_chart_with_llm(df, x_col, y_col, chart_desc)
    if llm_explanation:
        return llm_explanation

    # Rule-based fallback
    try:
        num_series = df[y_col].dropna()
        max_val = num_series.max()
        min_val = num_series.min()
        mean_val = num_series.mean()
        trend = "increasing" if num_series.iloc[-1] > num_series.iloc[0] else "decreasing"

        explanation = (
            f"This {chart_desc} shows the distribution of '{y_col}'. "
            f"Values range from {min_val:.2f} to {max_val:.2f}, "
            f"with an average of {mean_val:.2f}. "
            f"The overall trend appears to be {trend}."
        )
        return explanation
    except Exception:
        return f"This chart displays '{chart_desc}' and helps visualize patterns in your data."
