"""
Data Loader Module
Handles CSV parsing, column detection, and data cleaning for bank statements.
"""

import pandas as pd
import numpy as np
from datetime import datetime


# Common column name mappings
DATE_COLUMNS = ['date', 'transaction_date', 'trans_date', 'posting_date', 'value_date']
DESCRIPTION_COLUMNS = ['description', 'desc', 'memo', 'narrative', 'details', 'transaction_description', 'payee', 'name']
AMOUNT_COLUMNS = ['amount', 'transaction_amount', 'value', 'sum', 'debit/credit']
TYPE_COLUMNS = ['type', 'transaction_type', 'trans_type', 'cr/dr', 'credit/debit']
DEBIT_COLUMNS = ['debit', 'withdrawal', 'money_out', 'debit_amount']
CREDIT_COLUMNS = ['credit', 'deposit', 'money_in', 'credit_amount']


def detect_columns(df: pd.DataFrame) -> dict:
    """Auto-detect which columns map to date, description, amount, and type."""
    columns_lower = {col: col.lower().strip() for col in df.columns}
    mapping = {}

    for col, col_lower in columns_lower.items():
        if col_lower in DATE_COLUMNS:
            mapping['date'] = col
        elif col_lower in DESCRIPTION_COLUMNS:
            mapping['description'] = col
        elif col_lower in AMOUNT_COLUMNS:
            mapping['amount'] = col
        elif col_lower in TYPE_COLUMNS:
            mapping['type'] = col
        elif col_lower in DEBIT_COLUMNS:
            mapping['debit'] = col
        elif col_lower in CREDIT_COLUMNS:
            mapping['credit'] = col

    # Fallback: use positional detection if not all found
    if 'date' not in mapping:
        for col in df.columns:
            try:
                pd.to_datetime(df[col].dropna().head(10))
                mapping['date'] = col
                break
            except (ValueError, TypeError):
                continue

    if 'description' not in mapping:
        for col in df.columns:
            if col not in mapping.values() and df[col].dtype == 'object':
                mapping['description'] = col
                break

    if 'amount' not in mapping and 'debit' not in mapping:
        for col in df.columns:
            if col not in mapping.values():
                try:
                    cleaned = df[col].astype(str).str.replace(r'[,$()]', '', regex=True)
                    pd.to_numeric(cleaned.head(10))
                    mapping['amount'] = col
                    break
                except (ValueError, TypeError):
                    continue

    return mapping


def clean_amount(value):
    """Clean and parse amount values, handling currency symbols and parentheses."""
    if pd.isna(value):
        return 0.0
    s = str(value).strip()
    # Handle parenthetical negatives: (100.00) -> -100.00
    is_negative = '(' in s and ')' in s
    s = s.replace('$', '').replace(',', '').replace('(', '').replace(')', '').strip()
    try:
        amount = float(s)
        if is_negative:
            amount = -abs(amount)
        return amount
    except ValueError:
        return 0.0


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Load and clean a CSV bank statement.
    Returns a DataFrame with columns: Date, Description, Amount, Type, AbsAmount
    """
    # Read the CSV
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding='latin-1')

    if df.empty:
        raise ValueError("The uploaded file is empty.")

    # Detect columns
    col_map = detect_columns(df)

    if 'date' not in col_map or 'description' not in col_map:
        raise ValueError(
            "Could not detect Date and Description columns. "
            "Please ensure your CSV has columns named 'Date' and 'Description'."
        )

    # Build clean DataFrame
    clean_df = pd.DataFrame()

    # Parse dates
    clean_df['Date'] = pd.to_datetime(df[col_map['date']], infer_datetime_format=True, errors='coerce')

    # Description
    clean_df['Description'] = df[col_map['description']].astype(str).str.strip()

    # Amount handling
    if 'amount' in col_map:
        clean_df['Amount'] = df[col_map['amount']].apply(clean_amount)
    elif 'debit' in col_map and 'credit' in col_map:
        debits = df[col_map['debit']].apply(clean_amount)
        credits = df[col_map['credit']].apply(clean_amount)
        clean_df['Amount'] = credits - debits
    else:
        raise ValueError("Could not detect Amount or Debit/Credit columns.")

    # Type detection
    if 'type' in col_map:
        clean_df['Type'] = df[col_map['type']].astype(str).str.strip().str.title()
    else:
        clean_df['Type'] = clean_df['Amount'].apply(lambda x: 'Credit' if x > 0 else 'Debit')

    # Derived columns
    clean_df['AbsAmount'] = clean_df['Amount'].abs()
    clean_df['Month'] = clean_df['Date'].dt.to_period('M')
    clean_df['MonthStr'] = clean_df['Date'].dt.strftime('%b %Y')
    clean_df['DayOfWeek'] = clean_df['Date'].dt.day_name()

    # Drop rows with invalid dates
    clean_df = clean_df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

    return clean_df


def get_summary_stats(df: pd.DataFrame) -> dict:
    """Calculate high-level summary statistics."""
    total_income = df[df['Amount'] > 0]['Amount'].sum()
    total_expenses = df[df['Amount'] < 0]['Amount'].abs().sum()
    net_savings = total_income - total_expenses
    savings_rate = (net_savings / total_income * 100) if total_income > 0 else 0
    num_transactions = len(df)
    avg_transaction = df[df['Amount'] < 0]['AbsAmount'].mean() if len(df[df['Amount'] < 0]) > 0 else 0
    date_range = (df['Date'].min(), df['Date'].max())

    return {
        'total_income': total_income,
        'total_expenses': total_expenses,
        'net_savings': net_savings,
        'savings_rate': savings_rate,
        'num_transactions': num_transactions,
        'avg_expense': avg_transaction,
        'date_start': date_range[0],
        'date_end': date_range[1],
    }
