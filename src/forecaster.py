"""
Budget Forecaster Module
Uses linear regression and exponential smoothing for budget projections.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def forecast_spending(df: pd.DataFrame, months_ahead: int = 3) -> dict:
    """
    Forecast total spending for the next N months using linear regression.
    Returns forecast values and confidence intervals.
    """
    expenses = df[df['Amount'] < 0].copy()
    monthly = expenses.groupby('Month')['AbsAmount'].sum().reset_index()
    monthly = monthly.sort_values('Month')
    monthly['MonthIndex'] = range(len(monthly))

    if len(monthly) < 2:
        # Not enough data to forecast
        avg = monthly['AbsAmount'].mean() if len(monthly) > 0 else 0
        return {
            'historical': monthly,
            'forecast': pd.DataFrame({
                'MonthIndex': range(len(monthly), len(monthly) + months_ahead),
                'Predicted': [avg] * months_ahead,
                'Lower': [avg * 0.85] * months_ahead,
                'Upper': [avg * 1.15] * months_ahead,
            }),
            'trend': 'insufficient_data',
            'confidence': 'low',
        }

    # Fit linear regression
    X = monthly[['MonthIndex']]
    y = monthly['AbsAmount']
    model = LinearRegression()
    model.fit(X, y)

    # Calculate residual standard error
    predictions = model.predict(X)
    residuals = y - predictions
    std_error = residuals.std()

    # Forecast future months
    future_indices = np.arange(len(monthly), len(monthly) + months_ahead).reshape(-1, 1)
    future_predictions = model.predict(future_indices)

    # Confidence intervals (using 1.96 * SE for ~95% CI)
    ci_width = 1.96 * std_error
    lower_bound = np.maximum(0, future_predictions - ci_width)
    upper_bound = future_predictions + ci_width

    # Generate future month labels
    last_month = monthly['Month'].iloc[-1]
    future_months = pd.period_range(start=last_month + 1, periods=months_ahead, freq='M')

    forecast_df = pd.DataFrame({
        'Month': future_months.astype(str),
        'MonthIndex': range(len(monthly), len(monthly) + months_ahead),
        'Predicted': future_predictions,
        'Lower': lower_bound,
        'Upper': upper_bound,
    })

    # Determine trend
    slope = model.coef_[0]
    trend = 'increasing' if slope > 50 else ('decreasing' if slope < -50 else 'stable')

    # Monthly percentage change
    monthly_pct_change = (slope / monthly['AbsAmount'].mean() * 100) if monthly['AbsAmount'].mean() > 0 else 0

    return {
        'historical': monthly,
        'forecast': forecast_df,
        'trend': trend,
        'slope': slope,
        'monthly_pct_change': round(monthly_pct_change, 1),
        'confidence': 'high' if len(monthly) >= 4 else 'medium',
        'r_squared': model.score(X, y),
    }


def forecast_by_category(df: pd.DataFrame, months_ahead: int = 3) -> dict:
    """Forecast spending for each category."""
    expenses = df[df['Amount'] < 0].copy()
    category_forecasts = {}

    for category in expenses['Category'].unique():
        cat_data = expenses[expenses['Category'] == category]
        cat_monthly = cat_data.groupby('Month')['AbsAmount'].sum().reset_index()
        cat_monthly = cat_monthly.sort_values('Month')

        if len(cat_monthly) < 2:
            avg = cat_monthly['AbsAmount'].mean() if len(cat_monthly) > 0 else 0
            category_forecasts[category] = {
                'current_avg': avg,
                'predicted_next': avg,
                'trend': 'stable',
            }
            continue

        cat_monthly['MonthIndex'] = range(len(cat_monthly))
        X = cat_monthly[['MonthIndex']]
        y = cat_monthly['AbsAmount']

        model = LinearRegression()
        model.fit(X, y)

        next_idx = np.array([[len(cat_monthly)]])
        predicted = max(0, model.predict(next_idx)[0])

        slope = model.coef_[0]
        trend = 'increasing' if slope > 10 else ('decreasing' if slope < -10 else 'stable')

        category_forecasts[category] = {
            'current_avg': cat_monthly['AbsAmount'].mean(),
            'predicted_next': predicted,
            'trend': trend,
            'slope': slope,
        }

    return category_forecasts


def forecast_savings(df: pd.DataFrame, months_ahead: int = 3) -> dict:
    """Forecast savings trajectory."""
    monthly_income = df[df['Amount'] > 0].groupby('Month')['Amount'].sum()
    monthly_expense = df[df['Amount'] < 0].groupby('Month')['AbsAmount'].sum()

    savings = (monthly_income - monthly_expense).reset_index()
    savings.columns = ['Month', 'Savings']
    savings = savings.sort_values('Month')

    if len(savings) < 2:
        avg = savings['Savings'].mean() if len(savings) > 0 else 0
        return {
            'historical_savings': savings,
            'predicted_savings': [avg] * months_ahead,
            'cumulative_projected': savings['Savings'].sum() + avg * months_ahead,
            'trend': 'stable',
        }

    savings['MonthIndex'] = range(len(savings))
    X = savings[['MonthIndex']]
    y = savings['Savings']

    model = LinearRegression()
    model.fit(X, y)

    future_indices = np.arange(len(savings), len(savings) + months_ahead).reshape(-1, 1)
    predicted = model.predict(future_indices)

    slope = model.coef_[0]
    trend = 'improving' if slope > 20 else ('declining' if slope < -20 else 'stable')

    last_month = savings['Month'].iloc[-1]
    future_months = pd.period_range(start=last_month + 1, periods=months_ahead, freq='M')

    return {
        'historical_savings': savings,
        'predicted_savings': predicted.tolist(),
        'future_months': [str(m) for m in future_months],
        'cumulative_projected': savings['Savings'].sum() + predicted.sum(),
        'trend': trend,
        'monthly_trend_amount': round(slope, 2),
    }
