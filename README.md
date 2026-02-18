# 💰 Personal Finance Analyzer

AI-powered tool to analyze your bank statements and get spending insights, savings analysis, and budget forecasts.

## Features

- **📄 CSV Upload** — Smart auto-detection of Date, Description, Amount columns
- **🏷️ ML Categorization** — Auto-categorize expenses using keyword rules + Naive Bayes ML
- **💰 Savings Analysis** — Monthly income vs expense trends, savings rate tracking
- **💡 Smart Suggestions** — 50/30/20 budget benchmarking, spending spike alerts, recurring expense detection
- **🔮 Budget Forecasting** — Linear regression projections with confidence intervals

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
personal-finance-analyzer/
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Dependencies
├── assets/
│   └── style.css           # Premium dark theme
├── sample_data/
│   └── sample_bank_statement.csv
└── src/
    ├── __init__.py
    ├── data_loader.py      # CSV parsing & cleaning
    ├── categorizer.py      # ML expense categorization
    ├── savings_analyzer.py # Monthly trends & analysis
    ├── suggestions.py      # Spending recommendations
    └── forecaster.py       # Budget projections
```

## Supported CSV Formats

| Column | Accepted Names |
|--------|---------------|
| Date | date, transaction_date, posting_date |
| Description | description, memo, narrative, payee |
| Amount | amount, value, debit/credit |
| Type | type, transaction_type, cr/dr |

## Tech Stack

- **Python** + **Pandas** — Data processing
- **scikit-learn** — ML classification (TF-IDF + Naive Bayes)
- **Plotly** — Interactive charts
- **Streamlit** — Dashboard framework
