"""
AI Data Analyst Dashboard
Main Streamlit application entry point.
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import io

from data_loader import load_csv, get_column_info
from analysis import generate_summary_stats, detect_missing_values, get_basic_insights
from visualization import (
    plot_line_chart, plot_bar_chart, plot_histogram,
    plot_anomaly_chart, get_chart_explanation
)
from insights import generate_insights
from llm_helper import ask_question_about_data, generate_llm_insight
from anomaly import detect_anomalies
from utils import clean_dataframe, to_csv_download

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: -1px;
        background: linear-gradient(135deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        color: #888;
        font-size: 1rem;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .insight-box {
        background: linear-gradient(135deg, #0f0c29, #1a1a3e);
        border-left: 3px solid #00d4ff;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        margin: 0.4rem 0;
        font-size: 0.93rem;
        color: #e0e0e0;
    }
    .anomaly-box {
        background: linear-gradient(135deg, #1a0000, #2a0a0a);
        border-left: 3px solid #ff4444;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        margin: 0.4rem 0;
        font-size: 0.93rem;
        color: #ffcccc;
    }
    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
        color: #00d4ff;
        border-bottom: 1px solid #2a2a4a;
        padding-bottom: 6px;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff22, #7b2ff722);
        border: 1px solid #00d4ff55;
        color: #00d4ff;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 0.82rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #00d4ff44, #7b2ff744);
        border-color: #00d4ff;
    }
    .stTextInput > div > div > input {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        color: #e0e0e0;
    }
    div[data-testid="stSidebar"] {
        background: #0d0d1a;
        border-right: 1px solid #2a2a4a;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📊 AI Data Analyst</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a CSV · Get instant insights · Ask anything</p>', unsafe_allow_html=True)

# ── Session state init ─────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_fig" not in st.session_state:
    st.session_state.last_fig = None
if "last_chart_desc" not in st.session_state:
    st.session_state.last_chart_desc = ""

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if st.session_state.df is not None:
        df = st.session_state.cleaned_df

        st.markdown("---")
        st.markdown("### 🔍 Filter Columns")
        all_cols = df.columns.tolist()
        selected_cols = st.multiselect("Select columns to analyze", all_cols, default=all_cols)

        st.markdown("---")
        st.markdown("### 📈 Chart Settings")
        chart_type = st.selectbox("Chart Type", ["Auto", "Line Chart", "Bar Chart", "Histogram"])

        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        x_col = st.selectbox("X Axis", all_cols) if all_cols else None
        y_col = st.selectbox("Y Axis (numeric)", numeric_cols) if numeric_cols else None

        st.markdown("---")
        # Download cleaned dataset
        if st.button("⬇️ Download Cleaned CSV"):
            csv_data = to_csv_download(df[selected_cols] if selected_cols else df)
            st.download_button(
                label="Click to Download",
                data=csv_data,
                file_name="cleaned_data.csv",
                mime="text/csv",
            )

# ── File Upload & Load ─────────────────────────────────────────────────────────
if uploaded_file is not None:
    with st.spinner("Loading dataset..."):
        df_raw, error = load_csv(uploaded_file)

    if error:
        st.error(f"❌ {error}")
        st.stop()

    st.session_state.df = df_raw
    st.session_state.cleaned_df = clean_dataframe(df_raw.copy())
    df = st.session_state.cleaned_df

    # Apply column filter from sidebar
    try:
        selected_cols
    except NameError:
        selected_cols = df.columns.tolist()

    working_df = df[selected_cols] if selected_cols else df

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🗂 Data Preview", "📊 Analysis", "📈 Visualize", "🤖 Ask AI", "🚨 Anomalies"
    ])

    # ══ TAB 1: Data Preview ════════════════════════════════════════════════════
    with tab1:
        st.markdown('<p class="section-header">Dataset Preview</p>', unsafe_allow_html=True)
        st.dataframe(working_df.head(10), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{working_df.shape[0]:,}")
        col2.metric("Columns", working_df.shape[1])
        col3.metric("Missing Values", int(working_df.isnull().sum().sum()))

        st.markdown('<p class="section-header">Column Info</p>', unsafe_allow_html=True)
        col_info = get_column_info(working_df)
        st.dataframe(col_info, use_container_width=True)

    # ══ TAB 2: Analysis ════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<p class="section-header">Summary Statistics</p>', unsafe_allow_html=True)
        stats = generate_summary_stats(working_df)
        if stats is not None:
            st.dataframe(stats, use_container_width=True)
        else:
            st.info("No numeric columns to summarize.")

        st.markdown('<p class="section-header">Missing Values</p>', unsafe_allow_html=True)
        missing = detect_missing_values(working_df)
        if missing.empty:
            st.success("✅ No missing values detected!")
        else:
            st.dataframe(missing, use_container_width=True)

        st.markdown('<p class="section-header">Auto Insights</p>', unsafe_allow_html=True)
        insights = generate_insights(working_df)
        for insight in insights:
            st.markdown(f'<div class="insight-box">💡 {insight}</div>', unsafe_allow_html=True)

    # ══ TAB 3: Visualize ═══════════════════════════════════════════════════════
    with tab3:
        try:
            chart_type
            x_col
            y_col
        except NameError:
            chart_type = "Auto"
            numeric_cols = working_df.select_dtypes(include="number").columns.tolist()
            x_col = working_df.columns[0] if len(working_df.columns) > 0 else None
            y_col = numeric_cols[0] if numeric_cols else None

        fig = None
        chart_desc = ""

        if x_col and y_col:
            if chart_type == "Auto":
                # Simple heuristic: if x looks like dates or strings → bar/line, else histogram
                if pd.api.types.is_numeric_dtype(working_df[x_col]):
                    fig = plot_histogram(working_df, y_col)
                    chart_desc = f"Histogram of {y_col}"
                elif working_df[x_col].nunique() <= 20:
                    fig = plot_bar_chart(working_df, x_col, y_col)
                    chart_desc = f"Bar chart of {y_col} by {x_col}"
                else:
                    fig = plot_line_chart(working_df, x_col, y_col)
                    chart_desc = f"Line chart of {y_col} over {x_col}"
            elif chart_type == "Line Chart":
                fig = plot_line_chart(working_df, x_col, y_col)
                chart_desc = f"Line chart of {y_col} over {x_col}"
            elif chart_type == "Bar Chart":
                fig = plot_bar_chart(working_df, x_col, y_col)
                chart_desc = f"Bar chart of {y_col} by {x_col}"
            elif chart_type == "Histogram":
                fig = plot_histogram(working_df, y_col)
                chart_desc = f"Histogram of {y_col}"

        if fig:
            st.plotly_chart(fig, use_container_width=True)
            st.session_state.last_fig = fig
            st.session_state.last_chart_desc = chart_desc

            if st.button("🔍 Explain This Chart"):
                with st.spinner("Generating explanation..."):
                    explanation = get_chart_explanation(working_df, x_col, y_col, chart_desc)
                st.markdown(f'<div class="insight-box">🤖 {explanation}</div>', unsafe_allow_html=True)
        else:
            st.info("Select X and Y columns in the sidebar to generate a chart.")

        # Additional auto charts for numeric columns
        st.markdown('<p class="section-header">Auto-Generated Charts</p>', unsafe_allow_html=True)
        num_cols = working_df.select_dtypes(include="number").columns.tolist()
        if num_cols:
            cols = st.columns(min(len(num_cols), 2))
            for i, col in enumerate(num_cols[:4]):
                with cols[i % 2]:
                    auto_fig = plot_histogram(working_df, col)
                    st.plotly_chart(auto_fig, use_container_width=True)

    # ══ TAB 4: Ask AI ══════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<p class="section-header">Natural Language Query</p>', unsafe_allow_html=True)
        st.markdown("Ask anything about your data. The AI will answer based on your dataset.")

        # Display chat history
        for entry in st.session_state.chat_history:
            with st.chat_message(entry["role"]):
                st.write(entry["content"])

        user_question = st.chat_input("e.g. Which month had the highest sales?")

        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.write(user_question)

            with st.spinner("Thinking..."):
                answer = ask_question_about_data(working_df, user_question)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.write(answer)

        if st.button("🗑 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

    # ══ TAB 5: Anomalies ═══════════════════════════════════════════════════════
    with tab5:
        st.markdown('<p class="section-header">Anomaly Detection</p>', unsafe_allow_html=True)

        num_cols = working_df.select_dtypes(include="number").columns.tolist()
        if not num_cols:
            st.info("No numeric columns available for anomaly detection.")
        else:
            method = st.radio("Detection Method", ["IQR", "Z-Score"], horizontal=True)
            col_for_anomaly = st.selectbox("Select Column", num_cols)

            anomaly_df, anomaly_indices, summary = detect_anomalies(
                working_df, col_for_anomaly, method=method.lower().replace("-", "")
            )

            st.markdown(f'<div class="insight-box">📊 {summary}</div>', unsafe_allow_html=True)

            if anomaly_indices:
                st.markdown(f'<div class="anomaly-box">🚨 Found {len(anomaly_indices)} anomalies in <b>{col_for_anomaly}</b></div>',
                            unsafe_allow_html=True)
                anomaly_fig = plot_anomaly_chart(working_df, col_for_anomaly, anomaly_indices)
                st.plotly_chart(anomaly_fig, use_container_width=True)

                st.markdown('<p class="section-header">Anomalous Rows</p>', unsafe_allow_html=True)
                st.dataframe(anomaly_df, use_container_width=True)
            else:
                st.success("✅ No anomalies detected in this column.")

else:
    # ── Landing state ──────────────────────────────────────────────────────────
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 📤 Upload\nDrop any CSV file to get started instantly.")
    with col2:
        st.markdown("#### 🧠 Analyze\nAuto-generated stats, insights & anomaly detection.")
    with col3:
        st.markdown("#### 💬 Ask\nAsk questions in plain English about your data.")

    st.info("👈 Upload a CSV file using the sidebar to begin.")
