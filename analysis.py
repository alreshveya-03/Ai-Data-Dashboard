"""
analysis.py
Statistical analysis: summary stats, missing values, and basic auto-insights.
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def generate_summary_stats(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Generates descriptive statistics for all numeric columns.
    Adds median as an extra row since pandas describe() doesn't label it clearly.
    """
    num_df = df.select_dtypes(include="number")
    if num_df.empty:
        return None

    stats = num_df.describe().T  # Transpose for readability
    stats["median"] = num_df.median()
    stats["skewness"] = num_df.skew()
    stats["variance"] = num_df.var()

    # Round for display
    return stats.round(3)


def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame showing columns with missing values,
    their counts, and percentages.
    """
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)

    result = pd.DataFrame({
        "Column": missing_count.index,
        "Missing Count": missing_count.values,
        "Missing %": missing_pct.values,
    })

    # Only return columns that have missing values
    return result[result["Missing Count"] > 0].reset_index(drop=True)


def get_basic_insights(df: pd.DataFrame) -> List[str]:
    """
    Generate simple rule-based insights about the numeric columns.
    (This is the lightweight version; insights.py generates richer ones.)
    """
    insights = []
    num_cols = df.select_dtypes(include="number").columns.tolist()

    for col in num_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        max_val = series.max()
        min_val = series.min()
        mean_val = series.mean()

        if series.std() > 0:
            cv = (series.std() / abs(mean_val)) * 100 if mean_val != 0 else 0
            if cv > 50:
                insights.append(f"'{col}' is highly variable (CV={cv:.1f}%).")
            elif cv < 10:
                insights.append(f"'{col}' is very stable (CV={cv:.1f}%).")

        insights.append(
            f"'{col}' ranges from {min_val:.2f} to {max_val:.2f}, "
            f"with a mean of {mean_val:.2f}."
        )

    return insights
