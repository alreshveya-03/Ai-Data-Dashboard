"""
utils.py
General-purpose utility functions used across the dashboard.
"""

import pandas as pd
import numpy as np
import io
from typing import Optional


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs lightweight cleaning on a DataFrame:
    - Strips whitespace from string columns and column names
    - Attempts to parse object columns that look like numbers
    - Attempts to parse object columns that look like dates
    """
    # Clean column names
    df.columns = [str(c).strip() for c in df.columns]

    for col in df.columns:
        # Strip string values
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

            # Try numeric conversion
            try:
                converted = pd.to_numeric(df[col], errors="coerce")
                # Only convert if at least 70% of non-null values convert successfully
                non_null = df[col].notna().sum()
                if non_null > 0 and (converted.notna().sum() / non_null) >= 0.7:
                    df[col] = converted
                    continue
            except Exception:
                pass

            # Try date conversion
            try:
                converted = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
                non_null = df[col].notna().sum()
                if non_null > 0 and (converted.notna().sum() / non_null) >= 0.7:
                    df[col] = converted
                    continue
            except Exception:
                pass

    return df


def to_csv_download(df: pd.DataFrame) -> bytes:
    """
    Converts a DataFrame to CSV bytes for Streamlit download button.
    """
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def infer_time_column(df: pd.DataFrame) -> Optional[str]:
    """
    Tries to detect a time/date column in the dataframe.
    Returns the column name or None.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
        # Check column name hints
        if any(hint in col.lower() for hint in ["date", "time", "month", "year", "week", "day"]):
            return col
    return None


def safe_numeric(series: pd.Series) -> pd.Series:
    """Converts a Series to numeric, coercing errors to NaN."""
    return pd.to_numeric(series, errors="coerce")


def format_number(n: float, decimals: int = 2) -> str:
    """Formats a number with commas and fixed decimals."""
    try:
        if abs(n) >= 1_000_000:
            return f"{n / 1_000_000:.{decimals}f}M"
        elif abs(n) >= 1_000:
            return f"{n / 1_000:.{decimals}f}K"
        return f"{n:.{decimals}f}"
    except Exception:
        return str(n)
