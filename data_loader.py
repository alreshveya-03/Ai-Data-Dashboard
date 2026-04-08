"""
data_loader.py
Handles CSV file loading, validation, and column introspection.
"""

import pandas as pd
import io
from typing import Tuple, Optional


def load_csv(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load a CSV from a Streamlit UploadedFile object.
    Returns (dataframe, error_message). If successful, error_message is None.
    """
    try:
        # Read the file bytes
        content = uploaded_file.read()
        if len(content) == 0:
            return None, "The uploaded file is empty."

        # Try to decode and parse
        try:
            df = pd.read_csv(io.BytesIO(content))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(content), encoding="latin-1")

        if df.empty:
            return None, "The CSV file has no data rows."

        if df.shape[1] < 2:
            return None, "The CSV must have at least 2 columns."

        return df, None

    except pd.errors.EmptyDataError:
        return None, "The file is empty or has no parseable content."
    except pd.errors.ParserError as e:
        return None, f"CSV parse error: {e}"
    except Exception as e:
        return None, f"Unexpected error loading file: {e}"


def get_column_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame summarizing column names, types, non-null counts,
    unique value counts, and a sample value.
    """
    info_rows = []
    for col in df.columns:
        info_rows.append({
            "Column": col,
            "Type": str(df[col].dtype),
            "Non-Null Count": df[col].notna().sum(),
            "Null Count": df[col].isna().sum(),
            "Unique Values": df[col].nunique(),
            "Sample Value": str(df[col].dropna().iloc[0]) if df[col].notna().any() else "N/A",
        })
    return pd.DataFrame(info_rows)
