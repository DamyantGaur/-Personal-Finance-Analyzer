"""
Personal Finance Analyzer — Streamlit Dashboard
Upload your bank statement CSV and get AI-powered spending insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_csv, get_summary_stats
from src.categorizer import categorize_transactions, get_category_summary, get_monthly_category_breakdown
from src.savings_analyzer import get_monthly_summary, get_monthly_trends, get_weekday_analysis
from src.suggestions import generate_all_suggestions, SEVERITY_LEVELS
from src.forecaster import forecast_spending, forecast_by_category, forecast_savings

# ══════════════════════════════════════════════════════════════════════════
# Page Config
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Personal Finance Analyzer",
    page_icon="$",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# Plotly Theme
# ══════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter, sans-serif', color='#94a3b8', size=12),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor='rgba(255,255,255,0.06)', zerolinecolor='rgba(255,255,255,0.06)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.06)', zerolinecolor='rgba(255,255,255,0.06)'),
)

LEGEND_DEFAULT = dict(
    bgcolor='rgba(0,0,0,0)',
    font=dict(color='#94a3b8', size=11),
)

LEGEND_HORIZONTAL = dict(
    bgcolor='rgba(0,0,0,0)',
    font=dict(color='#94a3b8', size=11),
    orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
)

def plotly_layout(**overrides):
    """Build a Plotly layout dict with base styles + overrides."""
    layout = {**PLOTLY_LAYOUT_BASE}
    if 'legend' not in overrides:
        layout['legend'] = LEGEND_DEFAULT
    layout.update(overrides)
    return layout

CATEGORY_COLORS = {
    'Housing': '#6366f1',
    'Groceries': '#10b981',
    'Dining': '#f59e0b',
    'Transport': '#3b82f6',
    'Utilities': '#8b5cf6',
    'Shopping': '#ec4899',
    'Entertainment': '#06b6d4',
    'Subscriptions': '#f43f5e',
    'Healthcare': '#14b8a6',
    'Insurance': '#a855f7',
    'Income': '#22c55e',
    'Other': '#64748b',
}


def get_color_sequence():
    return list(CATEGORY_COLORS.values())


# ══════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size: 2.5rem; margin-bottom: 0.3rem;">$</div>
        <div class="hero-title" style="font-size:1.4rem;">Finance Analyzer</div>
        <div class="hero-subtitle" style="font-size:0.85rem;">AI-Powered Spending Insights</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Bank Statement",
        type=['csv'],
        help="Upload a CSV file with Date, Description, and Amount columns.",
    )

    # Sample data option
    use_sample = st.checkbox("Use sample data", value=uploaded_file is None)

    st.divider()

    st.markdown("""
    <div style="font-size:0.8rem; color:#64748b; padding:0.5rem 0;">
        <b>Supported Formats:</b><br>
        • CSV with Date, Description, Amount<br>
        • Separate Debit/Credit columns<br>
        • Auto-detects column names<br>
        <br>
        <b>Privacy:</b> All data is processed locally.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# Data Loading
# ══════════════════════════════════════════════════════════════════════════
@st.cache_data
def process_data(file_content):
    """Load, clean, and categorize uploaded data."""
    import io
    df = load_csv(io.BytesIO(file_content))
    df = categorize_transactions(df)
    return df


def load_sample_data():
    """Load the bundled sample data."""
    sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "sample_bank_statement.csv")
    if os.path.exists(sample_path):
        df = load_csv(sample_path)
        df = categorize_transactions(df)
        return df
    return None


# Determine data source
df = None
if uploaded_file is not None:
    try:
        file_content = uploaded_file.read()
        df = process_data(file_content)
        use_sample = False
    except Exception as e:
        st.error(f"❌ Error loading file: {str(e)}")
elif use_sample:
    df = load_sample_data()

# ══════════════════════════════════════════════════════════════════════════
# Empty State
# ══════════════════════════════════════════════════════════════════════════
if df is None or df.empty:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-state-icon" style="font-size:4rem;">$</div>
        <div class="empty-state-title">Upload Your Bank Statement</div>
        <div class="empty-state-text">
            Drag & drop a CSV file in the sidebar or tick "Use sample data" to explore.
            Get instant insights on your spending, savings, and budget forecasts.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════
# Process Data
# ══════════════════════════════════════════════════════════════════════════
stats = get_summary_stats(df)
category_summary = get_category_summary(df)
monthly_summary = get_monthly_summary(df)
trends = get_monthly_trends(df)
suggestions = generate_all_suggestions(df, stats)
spending_forecast = forecast_spending(df)
savings_fcast = forecast_savings(df)
cat_forecast = forecast_by_category(df)

# ══════════════════════════════════════════════════════════════════════════
# Header KPIs
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-title">Personal Finance Dashboard</div>
<div class="hero-subtitle">
    Analyzing {} transactions from {} to {}
</div>
""".format(
    stats['num_transactions'],
    stats['date_start'].strftime('%b %Y') if pd.notna(stats['date_start']) else '—',
    stats['date_end'].strftime('%b %Y') if pd.notna(stats['date_end']) else '—',
), unsafe_allow_html=True)

st.markdown("")

# KPI Row
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.metric("Total Income", f"${stats['total_income']:,.0f}")
with k2:
    st.metric("Total Expenses", f"${stats['total_expenses']:,.0f}")
with k3:
    delta_color = "normal" if stats['net_savings'] >= 0 else "inverse"
    st.metric(
        "Net Savings",
        f"${stats['net_savings']:,.0f}",
        delta=f"{stats['savings_rate']:.1f}% rate",
        delta_color=delta_color,
    )
with k4:
    st.metric("Avg Expense", f"${stats['avg_expense']:,.0f}")

st.markdown("")

# ══════════════════════════════════════════════════════════════════════════
# Tabs
# ══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Categories",
    "Savings",
    "Suggestions",
    "Forecast",
])

# ── Tab 1: Overview ──────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Monthly Income vs Expenses</div>', unsafe_allow_html=True)

    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Bar(
        x=monthly_summary['Month'],
        y=monthly_summary['Income'],
        name='Income',
        marker_color='#22c55e',
        marker_line_width=0,
        opacity=0.85,
    ))
    fig_monthly.add_trace(go.Bar(
        x=monthly_summary['Month'],
        y=monthly_summary['Expenses'],
        name='Expenses',
        marker_color='#f43f5e',
        marker_line_width=0,
        opacity=0.85,
    ))
    fig_monthly.add_trace(go.Scatter(
        x=monthly_summary['Month'],
        y=monthly_summary['Savings'],
        name='Net Savings',
        mode='lines+markers',
        line=dict(color='#6366f1', width=3),
        marker=dict(size=8, color='#6366f1'),
    ))
    fig_monthly.update_layout(**plotly_layout(
        barmode='group',
        height=420,
        legend=LEGEND_HORIZONTAL,
    ))
    st.plotly_chart(fig_monthly, use_container_width=True)

    # Spending over time line chart
    col_trend1, col_trend2 = st.columns(2)

    with col_trend1:
        st.markdown('<div class="section-header">Cumulative Savings</div>', unsafe_allow_html=True)
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=monthly_summary['Month'],
            y=monthly_summary['CumulativeSavings'],
            fill='tozeroy',
            fillcolor='rgba(99, 102, 241, 0.15)',
            line=dict(color='#6366f1', width=3),
            mode='lines',
        ))
        fig_cum.update_layout(**plotly_layout(height=300, showlegend=False))
        st.plotly_chart(fig_cum, use_container_width=True)

    with col_trend2:
        st.markdown('<div class="section-header">Spending by Day of Week</div>', unsafe_allow_html=True)
        weekday_data = get_weekday_analysis(df)
        fig_weekday = go.Figure()
        fig_weekday.add_trace(go.Bar(
            x=weekday_data['DayOfWeek'],
            y=weekday_data['AvgSpent'],
            marker=dict(
                color=weekday_data['AvgSpent'],
                colorscale=[[0, '#6366f1'], [0.5, '#a855f7'], [1, '#f43f5e']],
            ),
            marker_line_width=0,
        ))
        fig_weekday.update_layout(**plotly_layout(height=300, showlegend=False))
        st.plotly_chart(fig_weekday, use_container_width=True)

    # Recent transactions
    st.markdown('<div class="section-header">Recent Transactions</div>', unsafe_allow_html=True)
    recent = df.sort_values('Date', ascending=False).head(15)[['Date', 'Description', 'Category', 'Amount', 'Type']].copy()
    recent['Date'] = recent['Date'].dt.strftime('%b %d, %Y')
    recent['Amount'] = recent['Amount'].apply(lambda x: f"${x:,.2f}" if x > 0 else f"-${abs(x):,.2f}")
    st.dataframe(recent, use_container_width=True, hide_index=True)


# ── Tab 2: Categories ────────────────────────────────────────────────────
with tab2:
    col_pie, col_bar = st.columns([1, 1])

    with col_pie:
        st.markdown('<div class="section-header">Spending Distribution</div>', unsafe_allow_html=True)
        expenses_only = category_summary[category_summary['Category'] != 'Income']
        fig_pie = go.Figure(go.Pie(
            labels=expenses_only['Category'],
            values=expenses_only['TotalSpent'],
            hole=0.55,
            marker=dict(
                colors=[CATEGORY_COLORS.get(c, '#64748b') for c in expenses_only['Category']],
                line=dict(color='#0a0e1a', width=2),
            ),
            textfont=dict(color='white', size=12),
            textposition='outside',
            textinfo='label+percent',
            pull=[0.03] * len(expenses_only),
        ))
        fig_pie.update_layout(**plotly_layout(
            height=450,
            showlegend=False,
            annotations=[dict(
                text=f"<b>${expenses_only['TotalSpent'].sum():,.0f}</b><br><span style='font-size:11px'>Total Spent</span>",
                x=0.5, y=0.5, font_size=18, font_color='#f1f5f9', showarrow=False,
            )],
        ))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        st.markdown('<div class="section-header">Category Breakdown</div>', unsafe_allow_html=True)
        fig_bar = go.Figure(go.Bar(
            y=expenses_only['Category'],
            x=expenses_only['TotalSpent'],
            orientation='h',
            marker=dict(
                color=[CATEGORY_COLORS.get(c, '#64748b') for c in expenses_only['Category']],
                line_width=0,
            ),
            text=expenses_only.apply(lambda r: f"${r['TotalSpent']:,.0f} ({r['Percentage']}%)", axis=1),
            textposition='auto',
            textfont=dict(color='white', size=11),
        ))
        fig_bar.update_layout(**plotly_layout(
            height=450,
            yaxis=dict(autorange='reversed', gridcolor='rgba(255,255,255,0.06)'),
            showlegend=False,
        ))
        st.plotly_chart(fig_bar, use_container_width=True)

    # Monthly category breakdown stacked bar
    st.markdown('<div class="section-header">Monthly Category Trends</div>', unsafe_allow_html=True)
    monthly_cat = get_monthly_category_breakdown(df)
    fig_stacked = px.bar(
        monthly_cat,
        x='Month',
        y='Amount',
        color='Category',
        color_discrete_map=CATEGORY_COLORS,
        barmode='stack',
    )
    fig_stacked.update_layout(**plotly_layout(height=400))
    st.plotly_chart(fig_stacked, use_container_width=True)

    # Category details table
    st.markdown('<div class="section-header">Category Details</div>', unsafe_allow_html=True)
    display_summary = expenses_only[['Category', 'TotalSpent', 'TransactionCount', 'AvgTransaction', 'Percentage']].copy()
    display_summary.columns = ['Category', 'Total Spent ($)', 'Transactions', 'Avg ($)', '% of Total']
    display_summary['Total Spent ($)'] = display_summary['Total Spent ($)'].apply(lambda x: f"${x:,.2f}")
    display_summary['Avg ($)'] = display_summary['Avg ($)'].apply(lambda x: f"${x:,.2f}")
    st.dataframe(display_summary, use_container_width=True, hide_index=True)


# ── Tab 3: Savings ───────────────────────────────────────────────────────
with tab3:
    # Savings KPIs
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Avg Savings Rate", f"{trends['avg_savings_rate']}%")
    with s2:
        st.metric("Expense Trend", trends['expense_trend'].title(), delta=f"{trends['expense_change_pct']}%")
    with s3:
        st.metric("Best Month", trends['best_month'])
    with s4:
        st.metric("Worst Month", trends['worst_month'])

    st.markdown("")

    # Monthly savings rate chart
    st.markdown('<div class="section-header">Monthly Savings Rate</div>', unsafe_allow_html=True)
    fig_rate = go.Figure()
    colors = ['#22c55e' if r >= 20 else ('#f59e0b' if r >= 10 else '#f43f5e') for r in monthly_summary['SavingsRate']]
    fig_rate.add_trace(go.Bar(
        x=monthly_summary['Month'],
        y=monthly_summary['SavingsRate'],
        marker_color=colors,
        marker_line_width=0,
        text=monthly_summary['SavingsRate'].apply(lambda x: f"{x:.1f}%"),
        textposition='outside',
        textfont=dict(color='#94a3b8', size=12),
    ))
    fig_rate.add_hline(y=20, line_dash='dash', line_color='rgba(34,197,94,0.5)',
                       annotation_text='20% Target', annotation_font_color='#22c55e')
    fig_rate.update_layout(**plotly_layout(
        height=380, showlegend=False,
        yaxis=dict(title='Savings Rate (%)', gridcolor='rgba(255,255,255,0.06)'),
    ))
    st.plotly_chart(fig_rate, use_container_width=True)

    # Income vs Expense area chart
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown('<div class="section-header">Income Trend</div>', unsafe_allow_html=True)
        fig_income = go.Figure()
        fig_income.add_trace(go.Scatter(
            x=monthly_summary['Month'], y=monthly_summary['Income'],
            fill='tozeroy', fillcolor='rgba(34,197,94,0.12)',
            line=dict(color='#22c55e', width=3), mode='lines+markers',
            marker=dict(size=7, color='#22c55e'),
        ))
        fig_income.update_layout(**plotly_layout(height=280, showlegend=False))
        st.plotly_chart(fig_income, use_container_width=True)

    with col_s2:
        st.markdown('<div class="section-header">Expense Trend</div>', unsafe_allow_html=True)
        fig_expense = go.Figure()
        fig_expense.add_trace(go.Scatter(
            x=monthly_summary['Month'], y=monthly_summary['Expenses'],
            fill='tozeroy', fillcolor='rgba(244,63,94,0.12)',
            line=dict(color='#f43f5e', width=3), mode='lines+markers',
            marker=dict(size=7, color='#f43f5e'),
        ))
        fig_expense.update_layout(**plotly_layout(height=280, showlegend=False))
        st.plotly_chart(fig_expense, use_container_width=True)


# ── Tab 4: Suggestions ───────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Smart Spending Insights</div>', unsafe_allow_html=True)

    if not suggestions:
        st.success("Great job! No significant spending issues detected.")
    else:
        # Summary metrics
        critical_count = sum(1 for s in suggestions if s['severity'] == 'critical')
        warning_count = sum(1 for s in suggestions if s['severity'] == 'warning')
        total_potential = sum(s.get('potential_saving', 0) for s in suggestions)

        sg1, sg2, sg3 = st.columns(3)
        with sg1:
            st.metric("Critical Issues", critical_count)
        with sg2:
            st.metric("Warnings", warning_count)
        with sg3:
            st.metric("Potential Monthly Savings", f"${total_potential:,.0f}")

        st.markdown("")

        for suggestion in suggestions:
            severity_info = SEVERITY_LEVELS.get(suggestion['severity'], SEVERITY_LEVELS['info'])
            icon = severity_info['icon']
            label = severity_info['label']
            color = severity_info['color']

            potential = suggestion.get('potential_saving', 0)
            saving_badge = f" — Save up to **${potential:,.0f}/mo**" if potential > 0 else ""

            st.markdown(f"""
            <div class="suggestion-card {suggestion['severity']}">
                <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.5rem;">
                    <span style="font-size:1.3rem;">{icon}</span>
                    <span style="font-weight:700; font-size:1rem; color:{color};">{label}</span>
                    <span style="color:#64748b; font-size:0.8rem;">• {suggestion['category']}</span>
                </div>
                <div style="font-weight:600; font-size:1.05rem; color:#f1f5f9; margin-bottom:0.3rem;">
                    {suggestion['title']}
                </div>
                <div style="color:#94a3b8; font-size:0.92rem; line-height:1.6;">
                    {suggestion['description']}{saving_badge}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ── Tab 5: Forecast ──────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Budget Forecast (Next 3 Months)</div>', unsafe_allow_html=True)

    # Trend badge
    trend = spending_forecast['trend']
    if trend == 'increasing':
        badge_class, badge_text = 'badge-up', '↑ Spending Increasing'
    elif trend == 'decreasing':
        badge_class, badge_text = 'badge-down', '↓ Spending Decreasing'
    else:
        badge_class, badge_text = 'badge-stable', '→ Spending Stable'

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        st.markdown(f'<span class="forecast-badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)
    with fc2:
        conf = spending_forecast.get('confidence', 'N/A')
        st.markdown(f"**Confidence:** {conf.title()}")
    with fc3:
        r2 = spending_forecast.get('r_squared', 0)
        st.markdown(f"**R² Score:** {r2:.2f}" if isinstance(r2, float) else "")

    st.markdown("")

    # Forecast chart
    hist = spending_forecast['historical']
    fcast = spending_forecast['forecast']

    fig_forecast = go.Figure()

    # Historical spending
    fig_forecast.add_trace(go.Scatter(
        x=hist['Month'].astype(str),
        y=hist['AbsAmount'],
        name='Historical',
        mode='lines+markers',
        line=dict(color='#6366f1', width=3),
        marker=dict(size=8, color='#6366f1'),
    ))

    # Forecast line
    if 'Month' in fcast.columns:
        all_x = list(hist['Month'].astype(str)) + list(fcast['Month'])
        all_y = list(hist['AbsAmount']) + list(fcast['Predicted'])

        fig_forecast.add_trace(go.Scatter(
            x=[str(hist['Month'].iloc[-1])] + list(fcast['Month']),
            y=[hist['AbsAmount'].iloc[-1]] + list(fcast['Predicted']),
            name='Forecast',
            mode='lines+markers',
            line=dict(color='#f59e0b', width=3, dash='dash'),
            marker=dict(size=8, color='#f59e0b'),
        ))

        # Confidence interval
        fig_forecast.add_trace(go.Scatter(
            x=list(fcast['Month']) + list(fcast['Month'])[::-1],
            y=list(fcast['Upper']) + list(fcast['Lower'])[::-1],
            fill='toself',
            fillcolor='rgba(245,158,11,0.1)',
            line=dict(color='rgba(0,0,0,0)'),
            name='95% Confidence',
            showlegend=True,
        ))

    fig_forecast.update_layout(**plotly_layout(
        height=420,
        legend=LEGEND_HORIZONTAL,
        yaxis=dict(title='Monthly Spending ($)', gridcolor='rgba(255,255,255,0.06)'),
    ))
    st.plotly_chart(fig_forecast, use_container_width=True)

    # Savings forecast
    st.markdown('<div class="section-header">Savings Trajectory</div>', unsafe_allow_html=True)

    sav_trend = savings_fcast['trend']
    sav_badge = 'badge-down' if sav_trend == 'improving' else ('badge-up' if sav_trend == 'declining' else 'badge-stable')
    sav_text = f"{'↑ Savings Improving' if sav_trend == 'improving' else ('↓ Savings Declining' if sav_trend == 'declining' else '→ Savings Stable')}"

    sf1, sf2 = st.columns(2)
    with sf1:
        st.markdown(f'<span class="forecast-badge {sav_badge}">{sav_text}</span>', unsafe_allow_html=True)
    with sf2:
        st.markdown(f"**Projected Cumulative:** ${savings_fcast['cumulative_projected']:,.0f}")

    st.markdown("")

    # Savings forecast chart
    sav_hist = savings_fcast['historical_savings']
    fig_sav = go.Figure()
    fig_sav.add_trace(go.Scatter(
        x=sav_hist['Month'].astype(str),
        y=sav_hist['Savings'],
        mode='lines+markers',
        name='Historical Savings',
        line=dict(color='#22c55e', width=3),
        marker=dict(size=8, color='#22c55e'),
    ))

    if 'future_months' in savings_fcast and savings_fcast['future_months']:
        connect_x = [str(sav_hist['Month'].iloc[-1])] + savings_fcast['future_months']
        connect_y = [sav_hist['Savings'].iloc[-1]] + savings_fcast['predicted_savings']
        fig_sav.add_trace(go.Scatter(
            x=connect_x,
            y=connect_y,
            mode='lines+markers',
            name='Projected Savings',
            line=dict(color='#f59e0b', width=3, dash='dash'),
            marker=dict(size=8, color='#f59e0b'),
        ))

    fig_sav.add_hline(y=0, line_dash='dot', line_color='rgba(255,255,255,0.2)')
    fig_sav.update_layout(**plotly_layout(
        height=380,
        legend=LEGEND_HORIZONTAL,
        yaxis=dict(title='Monthly Savings ($)', gridcolor='rgba(255,255,255,0.06)'),
    ))
    st.plotly_chart(fig_sav, use_container_width=True)

    # Category-level forecasts
    st.markdown('<div class="section-header">Category Forecast</div>', unsafe_allow_html=True)

    forecast_rows = []
    for cat, data in cat_forecast.items():
        if cat == 'Income':
            continue
        trend_icon = '^' if data['trend'] == 'increasing' else ('v' if data['trend'] == 'decreasing' else '-')
        forecast_rows.append({
            'Category': cat,
            'Current Avg': f"${data['current_avg']:,.0f}",
            'Predicted Next': f"${data['predicted_next']:,.0f}",
            'Trend': f"{trend_icon} {data['trend'].title()}"
        })

    if forecast_rows:
        forecast_df = pd.DataFrame(forecast_rows)
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════
# Footer
# ══════════════════════════════════════════════════════════════════════════
st.markdown("")
st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem 0; color:#475569; font-size:0.8rem;">
    <span style="opacity:0.7;">Personal Finance Analyzer v1.0</span>
    <br><span style="opacity:0.5; font-size:0.75rem;">All data is processed locally — your privacy is protected.</span>
</div>
""", unsafe_allow_html=True)
