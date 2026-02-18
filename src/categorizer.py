"""
Expense Categorizer Module
Uses rule-based keyword matching + ML (TF-IDF + Naive Bayes) for expense classification.
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ── Category keyword rules ──────────────────────────────────────────────────
CATEGORY_RULES = {
    'Housing': [
        'rent', 'mortgage', 'property', 'hoa', 'housing', 'apartment', 'lease',
    ],
    'Groceries': [
        'grocery', 'groceries', 'whole foods', 'trader joe', 'aldi', 'kroger',
        'safeway', 'costco', 'walmart', 'target', 'publix', 'wegmans',
        'food market', 'supermarket', 'piggly', 'h-e-b',
    ],
    'Dining': [
        'restaurant', 'dinner', 'lunch', 'cafe', 'coffee', 'starbucks',
        'mcdonald', 'chipotle', 'panera', 'burger', 'pizza', 'sushi',
        'doordash', 'grubhub', 'uber eats', 'ubereats', 'postmates',
        'steakhouse', 'fine dining', 'thai restaurant', 'italian restaurant',
        'taco', 'bistro',
    ],
    'Transport': [
        'gas', 'fuel', 'shell', 'chevron', 'exxon', 'bp ', 'marathon',
        'uber ride', 'lyft', 'taxi', 'parking', 'toll', 'transit', 'metro',
        'bus', 'train', 'car maintenance', 'auto repair', 'oil change',
        'gas station',
    ],
    'Utilities': [
        'electric', 'water bill', 'gas bill', 'utility', 'internet',
        'phone bill', 'mobile', 'cable', 'sewer', 'trash',
    ],
    'Shopping': [
        'amazon', 'best buy', 'target', 'walmart', 'nike', 'zara', 'h&m',
        'nordstrom', 'macy', 'clothing', 'shoes', 'electronics', 'purchase',
        'shopping',
    ],
    'Entertainment': [
        'movie', 'concert', 'theater', 'bowling', 'mini golf', 'arcade',
        'theme park', 'escape room', 'amusement', 'ticket', 'museum',
        'zoo', 'festival',
    ],
    'Subscriptions': [
        'netflix', 'spotify', 'hulu', 'disney', 'hbo', 'youtube premium',
        'apple music', 'amazon prime', 'subscription', 'membership',
        'gym membership',
    ],
    'Healthcare': [
        'doctor', 'hospital', 'pharmacy', 'cvs', 'walgreens', 'medical',
        'dental', 'dentist', 'vision', 'eye doctor', 'urgent care',
        'prescription', 'copay', 'health', 'medication', 'clinic',
    ],
    'Insurance': [
        'insurance', 'geico', 'state farm', 'allstate', 'progressive',
        'premium', 'policy',
    ],
    'Income': [
        'salary', 'deposit', 'payroll', 'direct deposit', 'freelance',
        'payment received', 'refund', 'tax refund', 'dividend', 'interest',
        'bonus', 'side gig',
    ],
}


def _rule_based_categorize(description: str) -> str:
    """Categorize a transaction description using keyword rules."""
    desc_lower = description.lower()
    for category, keywords in CATEGORY_RULES.items():
        for keyword in keywords:
            if keyword in desc_lower:
                return category
    return 'Other'


def categorize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Categorize all transactions using a two-pass approach:
    1. Rule-based keyword matching (high confidence)
    2. ML classifier trained on rule-based labels (for ambiguous ones)
    """
    df = df.copy()

    # Pass 1: Rule-based
    df['Category'] = df['Description'].apply(_rule_based_categorize)

    # Pass 2: ML refinement for "Other" categories
    labeled = df[df['Category'] != 'Other']
    unlabeled = df[df['Category'] == 'Other']

    if len(labeled) >= 10 and len(unlabeled) > 0:
        try:
            pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(
                    max_features=500,
                    ngram_range=(1, 2),
                    stop_words='english',
                    lowercase=True,
                )),
                ('clf', MultinomialNB(alpha=0.1)),
            ])
            pipeline.fit(labeled['Description'], labeled['Category'])

            predictions = pipeline.predict(unlabeled['Description'])
            probabilities = pipeline.predict_proba(unlabeled['Description'])
            max_probs = probabilities.max(axis=1)

            # Only override "Other" if confidence is above threshold
            confident_mask = max_probs >= 0.4
            df.loc[unlabeled.index[confident_mask], 'Category'] = predictions[confident_mask]
        except Exception:
            pass  # Fall back to rule-based if ML fails

    return df


def get_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Get spending summary by category."""
    expenses = df[df['Amount'] < 0].copy()
    summary = expenses.groupby('Category').agg(
        TotalSpent=('AbsAmount', 'sum'),
        TransactionCount=('AbsAmount', 'count'),
        AvgTransaction=('AbsAmount', 'mean'),
        MaxTransaction=('AbsAmount', 'max'),
    ).sort_values('TotalSpent', ascending=False).reset_index()

    total = summary['TotalSpent'].sum()
    summary['Percentage'] = (summary['TotalSpent'] / total * 100).round(1)

    return summary


def get_monthly_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Get spending by category per month."""
    expenses = df[df['Amount'] < 0].copy()
    breakdown = expenses.groupby(['MonthStr', 'Category'])['AbsAmount'].sum().reset_index()
    breakdown.columns = ['Month', 'Category', 'Amount']
    return breakdown
