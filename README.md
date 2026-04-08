# 📊 AI Data Analyst Dashboard

A fully self-contained Streamlit dashboard that analyzes any CSV file instantly —
with auto-generated charts, insights, anomaly detection, and an AI Q&A feature.

---

## 🚀 Quick Start

### 1. Clone / Download the project
```bash
cd ai-data-dashboard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Set OpenAI API key for AI-powered answers
```bash
export OPENAI_API_KEY="sk-..."        # macOS / Linux
set OPENAI_API_KEY=sk-...             # Windows CMD
$env:OPENAI_API_KEY="sk-..."          # Windows PowerShell
```
> **No API key needed.** All features work with smart rule-based logic as a fallback.

### 4. Run the app
```bash
streamlit run app.py
```

The dashboard opens at **http://localhost:8501**

---

## 📁 Project Structure

```
ai-data-dashboard/
│
├── app.py              ← Main Streamlit UI (entry point)
├── data_loader.py      ← CSV loading & validation
├── analysis.py         ← Summary stats & missing value detection
├── visualization.py    ← Plotly chart generators
├── insights.py         ← Rule-based human-readable insights
├── llm_helper.py       ← OpenAI integration + rule-based NL Q&A fallback
├── anomaly.py          ← IQR & Z-Score anomaly detection
├── utils.py            ← Shared utility functions
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 🎯 Features

| Feature | Description |
|---|---|
| **File Upload** | Upload any CSV; auto-parsed and previewed |
| **Data Preview** | First 10 rows + column info table |
| **Summary Stats** | Mean, median, std, skewness, variance per column |
| **Missing Values** | Count and % of nulls per column |
| **Auto Insights** | Rule-based trend, correlation, and distribution insights |
| **Line Chart** | Time-series / sequential data |
| **Bar Chart** | Grouped/categorical comparisons |
| **Histogram** | Numeric distribution per column |
| **Explain Chart** | Button generates an explanation of the current chart |
| **NL Query** | Ask questions like "Which month had highest sales?" |
| **Anomaly Detection** | IQR or Z-Score with highlighted scatter plot |
| **Column Filter** | Sidebar: select which columns to analyze |
| **CSV Download** | Download cleaned/filtered dataset |

---

## 💬 Example Questions to Ask

- "Which row has the highest sales?"
- "What is the average revenue?"
- "How many missing values are there?"
- "Show me the trend for profit"
- "What are the column names?"

---

## 🔑 OpenAI Integration

When `OPENAI_API_KEY` is set, the dashboard uses **GPT-3.5-Turbo** for:
- Natural language Q&A (more nuanced answers)
- Chart explanations

Without the key, all features still work via built-in rule-based logic.

---

## 🧪 Testing with Sample Data

No data? Try this quick sample CSV (copy to `sample.csv`):

```
month,sales,revenue,customers
January,12000,45000,320
February,14500,52000,380
March,9800,35000,275
April,18000,63000,450
May,21000,74000,510
June,25000,89000,620
July,23000,81000,580
August,19000,67000,490
September,22000,78000,540
October,28000,95000,670
November,31000,108000,740
December,35000,125000,820
```

---

## ⚙️ Configuration

Edit these in `llm_helper.py`:
- `model`: Default is `gpt-3.5-turbo` (change to `gpt-4` for better answers)
- `max_tokens`: Default is 400

---

## 📄 License

MIT — free to use, modify, and distribute.
