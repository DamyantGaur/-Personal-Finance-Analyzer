"""
Expense Reduction Suggestions Module
Generates actionable insights to help users reduce spending.
"""

import pandas as pd
import numpy as np


# 50/30/20 Rule benchmarks (percentage of income)
BUDGET_GUIDELINES = {
    'Needs': {
        'categories': ['Housing', 'Groceries', 'Utilities', 'Healthcare', 'Insurance', 'Transport'],
        'target_pct': 50,
        'label': 'Needs (50%)',
    },
    'Wants': {
        'categories': ['Dining', 'Shopping', 'Entertainment', 'Subscriptions'],
        'target_pct': 30,
        'label': 'Wants (30%)',
    },
    'Savings': {
        'categories': [],
        'target_pct': 20,
        'label': 'Savings (20%)',
    },
}

SEVERITY_LEVELS = {
    'critical': {'icon': '[!]', 'label': 'Critical', 'color': '#ff4757'},
    'warning': {'icon': '[~]', 'label': 'Warning', 'color': '#ffa502'},
    'info': {'icon': '[i]', 'label': 'Tip', 'color': '#2ed573'},
}


def analyze_budget_rule(df: pd.DataFrame, stats: dict) -> list:
    """Analyze spending against the 50/30/20 rule."""
    suggestions = []
    total_income = stats['total_income']
    if total_income <= 0:
        return suggestions

    num_months = df['Month'].nunique()
    monthly_income = total_income / num_months if num_months > 0 else total_income
    expenses = df[df['Amount'] < 0].copy()

    for bucket_name, config in BUDGET_GUIDELINES.items():
        if bucket_name == 'Savings':
            actual_pct = stats['savings_rate']
            target_pct = config['target_pct']
            if actual_pct < target_pct:
                gap = target_pct - actual_pct
                severity = 'critical' if gap > 15 else ('warning' if gap > 5 else 'info')
                suggestions.append({
                    'title': f'Savings Rate Below Target',
                    'description': (
                        f'Your savings rate is **{actual_pct:.1f}%** vs. the recommended '
                        f'**{target_pct}%**. You need to save an additional '
                        f'**${(gap / 100 * monthly_income):.0f}/month** to hit the target.'
                    ),
                    'severity': severity,
                    'category': 'Savings',
                    'potential_saving': gap / 100 * monthly_income,
                })
        else:
            bucket_expenses = expenses[expenses['Category'].isin(config['categories'])]['AbsAmount'].sum()
            monthly_bucket = bucket_expenses / num_months if num_months > 0 else bucket_expenses
            actual_pct = (monthly_bucket / monthly_income * 100) if monthly_income > 0 else 0
            target_pct = config['target_pct']

            if actual_pct > target_pct:
                over = actual_pct - target_pct
                severity = 'critical' if over > 15 else ('warning' if over > 5 else 'info')
                suggestions.append({
                    'title': f'{config["label"]} Spending Over Budget',
                    'description': (
                        f'Your **{bucket_name}** spending is **{actual_pct:.1f}%** of income '
                        f'vs. the recommended **{target_pct}%**. '
                        f'Consider reducing by **${(over / 100 * monthly_income):.0f}/month**.'
                    ),
                    'severity': severity,
                    'category': bucket_name,
                    'potential_saving': over / 100 * monthly_income,
                })

    return suggestions


def detect_spending_spikes(df: pd.DataFrame) -> list:
    """Detect unusual spending spikes compared to historical averages."""
    suggestions = []
    expenses = df[df['Amount'] < 0].copy()
    if expenses.empty or df['Month'].nunique() < 2:
        return suggestions

    monthly_cat = expenses.groupby(['Month', 'Category'])['AbsAmount'].sum().reset_index()

    for category in monthly_cat['Category'].unique():
        cat_data = monthly_cat[monthly_cat['Category'] == category].sort_values('Month')
        if len(cat_data) < 2:
            continue

        avg_spend = cat_data['AbsAmount'].iloc[:-1].mean()
        last_spend = cat_data['AbsAmount'].iloc[-1]

        if avg_spend > 0:
            change_pct = ((last_spend - avg_spend) / avg_spend) * 100
            if change_pct > 30:
                severity = 'critical' if change_pct > 60 else 'warning'
                increase_amt = last_spend - avg_spend
                suggestions.append({
                    'title': f'{category} Spending Spike',
                    'description': (
                        f'Your **{category}** spending jumped **{change_pct:.0f}%** last month '
                        f'(${last_spend:.0f} vs. avg ${avg_spend:.0f}). '
                        f'That\'s **${increase_amt:.0f} more** than usual.'
                    ),
                    'severity': severity,
                    'category': category,
                    'potential_saving': increase_amt,
                })

    return suggestions


def detect_recurring_expenses(df: pd.DataFrame) -> list:
    """Identify recurring subscriptions and memberships."""
    suggestions = []
    expenses = df[df['Amount'] < 0].copy()
    num_months = df['Month'].nunique()

    if num_months < 2:
        return suggestions

    # Group by description and check frequency
    desc_monthly = expenses.groupby('Description').agg(
        Count=('Amount', 'count'),
        AvgAmount=('AbsAmount', 'mean'),
        TotalSpent=('AbsAmount', 'sum'),
    ).reset_index()

    # If a description appears in most months, it's likely recurring
    recurring = desc_monthly[desc_monthly['Count'] >= max(2, num_months * 0.5)]
    recurring = recurring.sort_values('TotalSpent', ascending=False)

    total_recurring = recurring['TotalSpent'].sum()
    monthly_recurring = total_recurring / num_months if num_months > 0 else total_recurring

    if len(recurring) > 0 and monthly_recurring > 50:
        top_items = recurring.head(5)
        items_str = ', '.join(
            f"{row['Description']} (${row['AvgAmount']:.0f}/mo)"
            for _, row in top_items.iterrows()
        )
        suggestions.append({
            'title': 'Review Recurring Expenses',
            'description': (
                f'You have **{len(recurring)} recurring charges** totaling '
                f'**${monthly_recurring:.0f}/month**. Top items: {items_str}. '
                f'Review if all of these are still needed.'
            ),
            'severity': 'info',
            'category': 'Subscriptions',
            'potential_saving': monthly_recurring * 0.2,  # assume 20% could be cut
        })

    return suggestions


def get_top_expenses(df: pd.DataFrame, n: int = 5) -> list:
    """Identify the single largest expense transactions."""
    suggestions = []
    expenses = df[df['Amount'] < 0].copy().sort_values('AbsAmount', ascending=False)

    if len(expenses) == 0:
        return suggestions

    top = expenses.head(n)
    largest = top.iloc[0]
    suggestions.append({
        'title': 'Largest Single Expense',
        'description': (
            f'Your biggest expense was **{largest["Description"]}** '
            f'at **${largest["AbsAmount"]:.2f}** on {largest["Date"].strftime("%b %d, %Y")}. '
            f'Top {n} expenses total **${top["AbsAmount"].sum():.2f}**.'
        ),
        'severity': 'info',
        'category': largest.get('Category', 'Other'),
        'potential_saving': 0,
    })

    return suggestions


def generate_all_suggestions(df: pd.DataFrame, stats: dict) -> list:
    """Generate all suggestion types and return sorted by severity."""
    all_suggestions = []
    all_suggestions.extend(analyze_budget_rule(df, stats))
    all_suggestions.extend(detect_spending_spikes(df))
    all_suggestions.extend(detect_recurring_expenses(df))
    all_suggestions.extend(get_top_expenses(df))

    severity_order = {'critical': 0, 'warning': 1, 'info': 2}
    all_suggestions.sort(key=lambda x: severity_order.get(x['severity'], 3))

    return all_suggestions
