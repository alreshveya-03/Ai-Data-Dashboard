"""
insights.py
Generates human-readable insights from the dataset using statistical analysis.
Fully rule-based — no API required.
"""

import pandas as pd
import numpy as np
from typing import List


def generate_insights(df: pd.DataFrame) -> List[str]:
    """
    Produce a list of human-readable insight strings covering:
    - Trends in numeric columns
    - Categorical distributions
    - Correlations
    - Notable values
    """
    insights = []
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # ── Numeric insights ──────────────────────────────────────────────────────
    for col in num_cols:
        series = df[col].dropna()
        if len(series) < 2:
            continue

        mean_val = series.mean()
        max_val = series.max()
        min_val = series.min()
        std_val = series.std()

        # Max/min location
        max_idx = series.idxmax()
        min_idx = series.idxmin()

        # Try to find a meaningful label for max/min (use first cat column if available)
        label_max = f"at row {max_idx}"
        label_min = f"at row {min_idx}"
        if cat_cols:
            label_col = cat_cols[0]
            try:
                label_max = f"when {label_col} = '{df.loc[max_idx, label_col]}'"
                label_min = f"when {label_col} = '{df.loc[min_idx, label_col]}'"
            except Exception:
                pass

        insights.append(
            f"The highest value of '{col}' is {max_val:.2f} ({label_max}), "
            f"and the lowest is {min_val:.2f} ({label_min})."
        )

        # Trend analysis (first half vs second half mean)
        half = len(series) // 2
        first_half_mean = series.iloc[:half].mean()
        second_half_mean = series.iloc[half:].mean()

        if abs(first_half_mean - second_half_mean) > 0.05 * abs(mean_val + 1e-9):
            direction = "increased" if second_half_mean > first_half_mean else "decreased"
            pct = abs((second_half_mean - first_half_mean) / (first_half_mean + 1e-9)) * 100
            insights.append(
                f"'{col}' has {direction} by ~{pct:.1f}% from the first half "
                f"to the second half of the dataset."
            )

        # High variability
        if mean_val != 0:
            cv = std_val / abs(mean_val)
            if cv > 0.5:
                insights.append(
                    f"'{col}' shows high variability (coefficient of variation = {cv:.2f}). "
                    "Consider investigating outliers."
                )

        # Skewness
        skew = series.skew()
        if abs(skew) > 1:
            direction = "right (positively)" if skew > 0 else "left (negatively)"
            insights.append(
                f"'{col}' is skewed {direction} (skewness = {skew:.2f}), "
                "indicating the presence of extreme values."
            )

    # ── Categorical insights ──────────────────────────────────────────────────
    for col in cat_cols:
        value_counts = df[col].value_counts()
        if value_counts.empty:
            continue

        top_val = value_counts.index[0]
        top_count = value_counts.iloc[0]
        top_pct = (top_count / len(df)) * 100

        insights.append(
            f"The most common value in '{col}' is '{top_val}', "
            f"appearing {top_count} times ({top_pct:.1f}% of rows)."
        )

        if len(value_counts) == 1:
            insights.append(f"'{col}' has only one unique value — it may not be useful for analysis.")
        elif len(value_counts) == len(df):
            insights.append(f"'{col}' has all unique values — it may be an ID or key column.")

    # ── Correlation insights ──────────────────────────────────────────────────
    if len(num_cols) >= 2:
        try:
            corr = df[num_cols].corr()
            # Find strongest correlation pair (excluding self-correlation)
            corr_pairs = []
            for i, c1 in enumerate(num_cols):
                for c2 in num_cols[i + 1:]:
                    corr_pairs.append((abs(corr.loc[c1, c2]), c1, c2, corr.loc[c1, c2]))

            if corr_pairs:
                corr_pairs.sort(reverse=True)
                best = corr_pairs[0]
                if abs(best[0]) > 0.5:
                    direction = "positively" if best[3] > 0 else "negatively"
                    insights.append(
                        f"'{best[1]}' and '{best[2]}' are strongly {direction} correlated "
                        f"(r = {best[3]:.2f})."
                    )
        except Exception:
            pass

    # ── Missing data note ─────────────────────────────────────────────────────
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        pct = (total_missing / df.size) * 100
        insights.append(
            f"The dataset has {total_missing} missing values ({pct:.1f}% of all cells). "
            "Consider imputation or removal."
        )

    # ── Row count note ────────────────────────────────────────────────────────
    insights.append(f"The dataset contains {len(df):,} rows and {len(df.columns)} columns.")

    if not insights:
        insights.append("Not enough data to generate meaningful insights.")

    return insights
