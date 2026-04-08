"""
anomaly.py
Detects outliers using IQR (Interquartile Range) or Z-Score methods.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List


def detect_anomalies(
    df: pd.DataFrame,
    col: str,
    method: str = "iqr",
    z_threshold: float = 3.0,
) -> Tuple[pd.DataFrame, List[int], str]:
    """
    Detects anomalies in a numeric column.

    Parameters
    ----------
    df        : Source DataFrame
    col       : Column name to analyze
    method    : 'iqr' or 'zscore'
    z_threshold: Z-score cutoff (used only for zscore method)

    Returns
    -------
    anomaly_df     : DataFrame of anomalous rows
    anomaly_indices: List of row indices flagged as anomalies
    summary        : Human-readable summary string
    """
    series = df[col].dropna()

    if series.empty:
        return pd.DataFrame(), [], f"No data in column '{col}'."

    if len(series) < 4:
        return pd.DataFrame(), [], "Not enough data points for anomaly detection (need ≥ 4)."

    anomaly_mask = pd.Series(False, index=df.index)

    if method == "iqr":
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        anomaly_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        summary = (
            f"IQR method on '{col}': Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}. "
            f"Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]."
        )

    elif method == "zscore":
        mean = series.mean()
        std = series.std()
        if std == 0:
            return pd.DataFrame(), [], f"'{col}' has zero variance — cannot compute Z-scores."
        z_scores = (df[col] - mean) / std
        anomaly_mask = z_scores.abs() > z_threshold
        summary = (
            f"Z-Score method on '{col}': mean={mean:.2f}, std={std:.2f}. "
            f"Flagging values beyond ±{z_threshold} standard deviations."
        )

    else:
        return pd.DataFrame(), [], f"Unknown method '{method}'. Use 'iqr' or 'zscore'."

    # Handle NaN in mask (rows where col was NaN)
    anomaly_mask = anomaly_mask.fillna(False)
    anomaly_df = df[anomaly_mask].copy()
    anomaly_df["__anomaly_value__"] = df.loc[anomaly_mask, col]

    anomaly_indices = anomaly_df.index.tolist()

    total = len(anomaly_indices)
    pct = (total / len(series)) * 100
    summary += f" Found {total} anomalies ({pct:.1f}% of non-null values)."

    return anomaly_df.drop(columns=["__anomaly_value__"]), anomaly_indices, summary
