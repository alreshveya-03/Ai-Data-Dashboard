"""
llm_helper.py
Handles all LLM interactions.
- Uses OpenAI API if OPENAI_API_KEY is set in environment.
- Falls back to intelligent rule-based logic if no API key is available.
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Optional


# ── Check for API key ──────────────────────────────────────────────────────────
def _get_api_key() -> Optional[str]:
    return os.environ.get("OPENAI_API_KEY", "").strip() or None


# ── OpenAI call wrapper ────────────────────────────────────────────────────────
def _call_openai(prompt: str, system: str = "You are a helpful data analyst.") -> Optional[str]:
    """
    Calls OpenAI chat completion API.
    Returns the response text or None if unavailable.
    """
    api_key = _get_api_key()
    if not api_key:
        return None

    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=400,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except ImportError:
        return None  # openai package not installed
    except Exception:
        return None  # API error, rate limit, etc.


# ── Data context builder ───────────────────────────────────────────────────────
def _build_data_context(df: pd.DataFrame, max_rows: int = 5) -> str:
    """Creates a compact text description of the dataframe for prompt injection."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    context = f"Dataset: {len(df)} rows × {len(df.columns)} columns.\n"
    context += f"Numeric columns: {', '.join(num_cols) if num_cols else 'none'}.\n"
    context += f"Categorical columns: {', '.join(cat_cols) if cat_cols else 'none'}.\n"

    if num_cols:
        stats = df[num_cols].describe().round(2).to_string()
        context += f"\nSummary statistics:\n{stats}\n"

    context += f"\nFirst {max_rows} rows:\n{df.head(max_rows).to_string(index=False)}\n"
    return context


# ── Rule-based Q&A fallback ────────────────────────────────────────────────────
def _rule_based_answer(df: pd.DataFrame, question: str) -> str:
    """
    Answers common data questions using pattern matching and pandas operations.
    """
    q = question.lower()
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    # ── Find the most relevant numeric column mentioned in the question ────────
    mentioned_num_col = None
    for col in num_cols:
        if col.lower() in q:
            mentioned_num_col = col
            break
    if not mentioned_num_col and num_cols:
        mentioned_num_col = num_cols[0]  # default to first

    # ── Find the most relevant categorical column ──────────────────────────────
    mentioned_cat_col = None
    for col in cat_cols:
        if col.lower() in q:
            mentioned_cat_col = col
            break
    if not mentioned_cat_col and cat_cols:
        mentioned_cat_col = cat_cols[0]

    # ── Pattern: highest / maximum ────────────────────────────────────────────
    if any(w in q for w in ["highest", "maximum", "max", "most", "top"]):
        if mentioned_num_col:
            idx = df[mentioned_num_col].idxmax()
            val = df[mentioned_num_col].max()
            row_label = ""
            if mentioned_cat_col:
                try:
                    row_label = f" (when {mentioned_cat_col} = '{df.loc[idx, mentioned_cat_col]}')"
                except Exception:
                    pass
            return (
                f"The highest value of '{mentioned_num_col}' is **{val:.2f}**{row_label}, "
                f"found at row index {idx}."
            )

    # ── Pattern: lowest / minimum ─────────────────────────────────────────────
    if any(w in q for w in ["lowest", "minimum", "min", "least"]):
        if mentioned_num_col:
            idx = df[mentioned_num_col].idxmin()
            val = df[mentioned_num_col].min()
            row_label = ""
            if mentioned_cat_col:
                try:
                    row_label = f" (when {mentioned_cat_col} = '{df.loc[idx, mentioned_cat_col]}')"
                except Exception:
                    pass
            return (
                f"The lowest value of '{mentioned_num_col}' is **{val:.2f}**{row_label}, "
                f"found at row index {idx}."
            )

    # ── Pattern: average / mean ───────────────────────────────────────────────
    if any(w in q for w in ["average", "mean", "avg"]):
        if mentioned_num_col:
            val = df[mentioned_num_col].mean()
            return f"The average of '{mentioned_num_col}' is **{val:.2f}**."

    # ── Pattern: total / sum ──────────────────────────────────────────────────
    if any(w in q for w in ["total", "sum", "overall"]):
        if mentioned_num_col:
            val = df[mentioned_num_col].sum()
            return f"The total sum of '{mentioned_num_col}' is **{val:.2f}**."

    # ── Pattern: count / how many rows ───────────────────────────────────────
    if any(w in q for w in ["how many", "count", "number of rows", "size"]):
        return f"The dataset has **{len(df):,} rows** and **{len(df.columns)} columns**."

    # ── Pattern: missing / null ────────────────────────────────────────────────
    if any(w in q for w in ["missing", "null", "nan", "empty"]):
        total = df.isnull().sum().sum()
        if total == 0:
            return "There are **no missing values** in the dataset."
        details = df.isnull().sum()
        details = details[details > 0]
        detail_str = ", ".join([f"{c}: {v}" for c, v in details.items()])
        return f"The dataset has **{total} missing values**: {detail_str}."

    # ── Pattern: columns / what columns ──────────────────────────────────────
    if any(w in q for w in ["column", "field", "variable", "feature"]):
        return f"The dataset has these columns: **{', '.join(df.columns.tolist())}**."

    # ── Pattern: trend ────────────────────────────────────────────────────────
    if any(w in q for w in ["trend", "increase", "decrease", "grow", "drop", "change"]):
        if mentioned_num_col:
            series = df[mentioned_num_col].dropna()
            half = len(series) // 2
            first = series.iloc[:half].mean()
            second = series.iloc[half:].mean()
            direction = "increased" if second > first else "decreased"
            pct = abs((second - first) / (first + 1e-9)) * 100
            return (
                f"'{mentioned_num_col}' has **{direction} by ~{pct:.1f}%** "
                f"comparing the first half (mean={first:.2f}) to the second half (mean={second:.2f})."
            )

    # ── Pattern: describe / summary ───────────────────────────────────────────
    if any(w in q for w in ["describe", "summary", "overview", "statistics"]):
        if mentioned_num_col:
            desc = df[mentioned_num_col].describe().round(2)
            lines = [f"{k}: {v}" for k, v in desc.items()]
            return f"Summary for '{mentioned_num_col}':\n" + "\n".join(lines)

    # ── Default fallback ──────────────────────────────────────────────────────
    if num_cols:
        summaries = []
        for col in num_cols[:3]:
            summaries.append(
                f"'{col}': min={df[col].min():.2f}, max={df[col].max():.2f}, mean={df[col].mean():.2f}"
            )
        return (
            "I couldn't find an exact match for your question. Here are some quick stats:\n"
            + "\n".join(summaries)
            + "\n\nTry asking: 'What is the highest [column]?' or 'What is the average [column]?'"
        )

    return (
        "I couldn't process that question. Try asking about specific column names, "
        "like 'What is the maximum sales?' or 'Show me average revenue'."
    )


# ── Public API ─────────────────────────────────────────────────────────────────
def ask_question_about_data(df: pd.DataFrame, question: str) -> str:
    """
    Main entry point for NL query answering.
    Uses OpenAI if available, otherwise falls back to rule-based logic.
    """
    # Try LLM
    context = _build_data_context(df)
    prompt = (
        f"Here is information about a dataset:\n{context}\n\n"
        f"Answer this question concisely and helpfully:\n{question}"
    )
    llm_answer = _call_openai(prompt, system="You are an expert data analyst. Answer questions about datasets clearly and concisely. Use numbers from the data provided.")
    if llm_answer:
        return llm_answer

    # Rule-based fallback
    return _rule_based_answer(df, question)


def generate_llm_insight(df: pd.DataFrame) -> Optional[str]:
    """
    Ask the LLM to generate a one-paragraph insight about the dataset.
    Returns None if LLM is unavailable.
    """
    context = _build_data_context(df)
    prompt = (
        f"Given this dataset:\n{context}\n\n"
        "Write 2-3 concise, specific, data-backed insights a business analyst would find valuable. "
        "Be concrete — mention actual numbers."
    )
    return _call_openai(prompt)


def explain_chart_with_llm(df: pd.DataFrame, x_col: str, y_col: str, chart_desc: str) -> Optional[str]:
    """
    Ask the LLM to explain the current chart in simple terms.
    Returns None if LLM is unavailable.
    """
    try:
        context = _build_data_context(df[[x_col, y_col]].dropna())
    except Exception:
        context = _build_data_context(df)

    prompt = (
        f"A user is looking at a {chart_desc}.\n"
        f"Dataset context:\n{context}\n\n"
        "Explain what this chart shows in 2-3 simple sentences. "
        "Mention specific trends, peaks, or patterns visible in the data."
    )
    return _call_openai(prompt)
