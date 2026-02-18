"""
Savings Analyzer Module
Monthly income vs. expense analysis, savings rate trends, and category trends.
"""

import pandas as pd
import numpy as np


def get_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate monthly income, expenses, savings, and savings rate.
    Returns a DataFrame with one row per month.
    """
    monthly = df.groupby('Month').agg(
        Income=('Amount', lambda x: x[x > 0].sum()),
        Expenses=('Amount', lambda x: x[x < 0].abs().sum()),
        NetFlow=('Amount', 'sum'),
        TransactionCount=('Amount', 'count'),
    ).reset_index()

    monthly['Savings'] = monthly['Income'] - monthly['Expenses']
    monthly['SavingsRate'] = np.where(
        monthly['Income'] > 0,
        (monthly['Savings'] / monthly['Income'] * 100).round(1),
        0
    )
    monthly['CumulativeSavings'] = monthly['Savings'].cumsum()
    monthly['Month'] = monthly['Month'].astype(str)

    return monthly


def get_monthly_trends(df: pd.DataFrame) -> dict:
    """Analyze month-over-month trends in income and expenses."""
    monthly = get_monthly_summary(df)

    if len(monthly) < 2:
        return {
            'expense_trend': 'stable',
            'income_trend': 'stable',
            'expense_change_pct': 0,
            'income_change_pct': 0,
            'best_month': monthly.iloc[0]['Month'] if len(monthly) > 0 else 'N/A',
            'worst_month': monthly.iloc[0]['Month'] if len(monthly) > 0 else 'N/A',
            'avg_savings_rate': monthly['SavingsRate'].mean() if len(monthly) > 0 else 0,
        }

    # Calculate trends using last two months
    last_expense = monthly['Expenses'].iloc[-1]
    prev_expense = monthly['Expenses'].iloc[-2]
    expense_change = ((last_expense - prev_expense) / prev_expense * 100) if prev_expense > 0 else 0

    last_income = monthly['Income'].iloc[-1]
    prev_income = monthly['Income'].iloc[-2]
    income_change = ((last_income - prev_income) / prev_income * 100) if prev_income > 0 else 0

    best_idx = monthly['SavingsRate'].idxmax()
    worst_idx = monthly['SavingsRate'].idxmin()

    return {
        'expense_trend': 'increasing' if expense_change > 5 else ('decreasing' if expense_change < -5 else 'stable'),
        'income_trend': 'increasing' if income_change > 5 else ('decreasing' if income_change < -5 else 'stable'),
        'expense_change_pct': round(expense_change, 1),
        'income_change_pct': round(income_change, 1),
        'best_month': monthly.iloc[best_idx]['Month'],
        'worst_month': monthly.iloc[worst_idx]['Month'],
        'avg_savings_rate': round(monthly['SavingsRate'].mean(), 1),
    }


def get_category_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze spending trends by category across months."""
    expenses = df[df['Amount'] < 0].copy()
    trends = expenses.groupby(['Month', 'Category'])['AbsAmount'].sum().reset_index()
    trends.columns = ['Month', 'Category', 'Spent']
    trends['Month'] = trends['Month'].astype(str)

    # Calculate month-over-month change per category
    pivoted = trends.pivot(index='Month', columns='Category', values='Spent').fillna(0)
    changes = pivoted.pct_change() * 100

    return trends, changes


def get_weekday_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze spending patterns by day of week."""
    expenses = df[df['Amount'] < 0].copy()
    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    analysis = expenses.groupby('DayOfWeek').agg(
        TotalSpent=('AbsAmount', 'sum'),
        AvgSpent=('AbsAmount', 'mean'),
        Count=('AbsAmount', 'count'),
    ).reindex(weekday_order).reset_index()

    return analysis
