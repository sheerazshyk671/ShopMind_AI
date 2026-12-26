"""
ShopMind AI — Interactive Streamlit Web Application
A Prescriptive Decision Support System for E-Commerce & Retail Sellers.
"""

import os
import sys
from pathlib import Path

# Ensure project root directory is always on sys.path regardless of where streamlit is run from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import importlib
import src.optimizer
importlib.reload(src.optimizer)
from src.optimizer import allocate_budget

# Page configuration
st.set_page_config(
    page_title="ShopMind AI — Smart Budget Allocation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Corporate Look
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #0D9488;
        font-weight: 600;
        margin-bottom: 20px;
    }
    .kpi-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 5px solid #1E3A8A;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
    .kpi-title {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #0F172A;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #0D9488;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# App Header
st.markdown('<div class="main-title">🛍️ ShopMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Smart E-Commerce Sales Forecasting & Inventory Budget Allocation System (PKR)</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://img.icons8.com/isometric/100/shopping-cart-loaded.png", width=70)
st.sidebar.header("⚙️ Seller Configuration")

budget_input = st.sidebar.number_input(
    "Total Procurement Budget (PKR / Rs.)",
    min_value=50000,
    max_value=10000000,
    value=500000,
    step=25000,
    format="%d",
    help="Enter the total budget you have available to invest in stock."
)

st.sidebar.markdown("---")
st.sidebar.subheader("📅 Date & Seasonal Context")

procurement_date = st.sidebar.date_input(
    "Planning / Procurement Date",
    value=pd.Timestamp.now().date(),
    help="Current date used to infer Month, Day, Day-of-Week, and Season."
)

special_event = st.sidebar.selectbox(
    "Seasonal / Festive Timing",
    [
        "Regular Business Cycle",
        "Pre-Eid / Ramadan Shopping Rush (High Fashion & Footwear Surge)",
        "Late Winter / End of Season (Anti-Dead-Stock Clearance)",
        "Winter Wedding Season (Formal Suits, Crockery, Bedding)",
        "Summer Peak (T-Shirts, Fans, Juicers)"
    ],
    index=0,
    help="Select market conditions or festive rush to adjust demand multipliers."
)

st.sidebar.markdown("---")
st.sidebar.subheader("📦 Product Catalog Input")

data_source = st.sidebar.radio(
    "Catalog Source:",
    ["Use Preloaded Pakistani Retail Catalog", "Upload Custom Procurement CSV"],
    index=0
)

uploaded_file = None
if data_source == "Upload Custom Procurement CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV (Required columns: product_id, product_name, category, wholesale_cost_pkr, selling_price_pkr, current_stock_in_hand)",
        type=["csv"]
    )
    with open("templates/sample_pakistan_procurement.csv", "rb") as f:
        st.sidebar.download_button(
            "📥 Download Sample CSV Template",
            data=f,
            file_name="sample_pakistan_procurement.csv",
            mime="text/csv"
        )

# Load data based on selection
if data_source == "Upload Custom Procurement CSV" and uploaded_file is not None:
    try:
        candidate_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {len(candidate_df)} custom products!")
    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")
        candidate_df = pd.read_csv("templates/sample_pakistan_procurement.csv")
else:
    candidate_df = pd.read_csv("templates/sample_pakistan_procurement.csv")

# Main Content Area
col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_opt = st.button("⚡ Optimize Purchase Plan", type="primary", use_container_width=True)
with col_info:
    st.caption(f"Ready to replenish **{len(candidate_df)} items** with a budget of **Rs. {budget_input:,.0f}**")

# Run optimization
with st.spinner("Calculating optimal stock replenishment allocation..."):
    results_df, summary = allocate_budget(
        candidate_df, 
        total_budget_pkr=budget_input, 
        procurement_date=procurement_date, 
        special_event=special_event
    )

st.info(f"🗓️ **Active Context:** Date: **{procurement_date.strftime('%B %d, %Y')}** | Scenario: **{special_event}**")

# Display KPI Cards
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Budget</div>
        <div class="kpi-value">Rs. {summary['Total_Budget_PKR']:,.0f}</div>
        <div class="kpi-sub">Available Capital</div>
    </div>
    """, unsafe_allow_html=True)
    
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Capital Invested</div>
        <div class="kpi-value">Rs. {summary['Total_Spent_PKR']:,.0f}</div>
        <div class="kpi-sub">{(summary['Total_Spent_PKR']/summary['Total_Budget_PKR']*100):.1f}% Budget Utilized</div>
    </div>
    """, unsafe_allow_html=True)
    
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Unspent Cash</div>
        <div class="kpi-value">Rs. {summary['Remaining_Budget_PKR']:,.0f}</div>
        <div class="kpi-sub">Safeguarded Liquidity</div>
    </div>
    """, unsafe_allow_html=True)
    
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Expected Profit</div>
        <div class="kpi-value">Rs. {summary['Projected_Net_Profit_PKR']:,.0f}</div>
        <div class="kpi-sub">Projected Net Margin</div>
    </div>
    """, unsafe_allow_html=True)
    
with k5:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Expected ROI</div>
        <div class="kpi-value">{summary['Expected_ROI_Percent']}%</div>
        <div class="kpi-sub">{summary['Total_Units_Procured']} New Units</div>
    </div>
    """, unsafe_allow_html=True)

tab_plan, tab_visual = st.tabs(["📋 Purchase Plan", "📈 Visual Insights"])

with tab_plan:
    st.markdown("### 📋 Recommended Stock Purchase Order (Replenishment Plan)")

    # Filter and format table
    display_df = results_df.copy()
    display_df['Status'] = display_df['Recommended_Purchase_Units'].apply(
        lambda x: "✅ Purchase" if x > 0 else "❌ Skip (Stock Full)"
    )

    cols_order = [
        'Status', 'product_name', 'category', 'Seasonal_Impact', 'wholesale_cost_pkr', 'selling_price_pkr',
        'current_stock_in_hand', 'Predicted_Demand_Horizon', 'Net_Restock_Needed',
        'Recommended_Purchase_Units', 'Allocated_Cost_PKR', 'Projected_Profit_PKR'
    ]

    formatted_df = display_df[cols_order].rename(columns={
        'product_name': 'Product Name',
        'category': 'Category',
        'Seasonal_Impact': 'Market / Seasonal Dynamics',
        'wholesale_cost_pkr': 'Wholesale Cost (Rs.)',
        'selling_price_pkr': 'Retail Price (Rs.)',
        'current_stock_in_hand': 'Current Stock in Hand',
        'Predicted_Demand_Horizon': 'Forecasted Total Demand',
        'Net_Restock_Needed': 'Net Restock Needed',
        'Recommended_Purchase_Units': 'Recommended Buy Qty',
        'Allocated_Cost_PKR': 'Allocated Spend (Rs.)',
        'Projected_Profit_PKR': 'Projected Profit (Rs.)'
    })

    st.dataframe(
        formatted_df.style.format({
            'Wholesale Cost (Rs.)': 'Rs. {:,.0f}',
            'Retail Price (Rs.)': 'Rs. {:,.0f}',
            'Allocated Spend (Rs.)': 'Rs. {:,.0f}',
            'Projected Profit (Rs.)': 'Rs. {:,.0f}',
            'Current Stock in Hand': '{:d}',
            'Forecasted Total Demand': '{:d}',
            'Net Restock Needed': '{:d}',
            'Recommended Buy Qty': '{:d}'
        }),
        use_container_width=True,
        height=420
    )

    # Export CSV Button
    csv_data = formatted_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Recommended Purchase Order (CSV)",
        data=csv_data,
        file_name="ShopMind_AI_Purchase_Order.csv",
        mime="text/csv"
    )


with tab_visual:
    st.markdown("### 📈 Visual Replenishment Insights")

    # Shared cohesive color palette
    CAT_COLORS = {
        'Fashion': '#1E3A8A',
        'Home & Furniture': '#0D9488',
        'Electronic': '#F59E0B',
    }
    CHART_FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color="#1E293B")


    def _short_name(name, max_len=32):
        s = str(name)
        return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


    # Filter active purchase items (fallback to full df if none)
    active_df = results_df[results_df['Recommended_Purchase_Units'] > 0].copy()
    if active_df.empty:
        active_df = results_df.copy()

    # -------------------------------------------------------------------------
    # ROW 1: Budget Allocation Donut + Investment vs Profit by Category
    # -------------------------------------------------------------------------
    vcol1, vcol2 = st.columns(2)

    with vcol1:
        cat_summary = (
            results_df.groupby('category', as_index=False)
            .agg(
                Allocated_Cost_PKR=('Allocated_Cost_PKR', 'sum'),
                Projected_Profit_PKR=('Projected_Profit_PKR', 'sum'),
                Units=('Recommended_Purchase_Units', 'sum'),
            )
        )
        cat_summary = cat_summary[cat_summary['Allocated_Cost_PKR'] > 0]

        total_spent_val = float(summary['Total_Spent_PKR'])
        center_label = f"<b>Rs. {total_spent_val/1000:,.0f}k</b><br><span style='font-size:11px;color:#64748B'>Invested</span>"

        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=cat_summary['category'],
                    values=cat_summary['Allocated_Cost_PKR'],
                    hole=0.62,
                    marker=dict(
                        colors=[CAT_COLORS.get(c, '#6366F1') for c in cat_summary['category']],
                        line=dict(color='#FFFFFF', width=3),
                    ),
                    textinfo='percent',
                    textfont=dict(size=13, color='#FFFFFF'),
                    hovertemplate="<b>%{label}</b><br>Spend: Rs. %{value:,.0f}<br>Share: %{percent}<extra></extra>",
                    sort=False,
                )
            ]
        )
        fig_pie.update_layout(
            title=dict(text="Budget Spend by Category", font=dict(size=15, color='#0F172A'), x=0.02),
            font=CHART_FONT,
            height=370,
            margin=dict(t=55, b=50, l=20, r=20),
            legend=dict(orientation='h', yanchor='top', y=-0.05, xanchor='center', x=0.5, font=dict(size=12)),
            annotations=[dict(text=center_label, x=0.5, y=0.5, font_size=18, showarrow=False, font=CHART_FONT)],
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with vcol2:
        fig_cat_bar = go.Figure()
        fig_cat_bar.add_trace(
            go.Bar(
                name='Capital Invested',
                x=cat_summary['category'],
                y=cat_summary['Allocated_Cost_PKR'],
                marker_color='#1E3A8A',
                marker_line_width=0,
                text=[f"Rs. {v/1000:,.0f}k" for v in cat_summary['Allocated_Cost_PKR']],
                textposition='outside',
                textfont=dict(size=11, color='#1E293B'),
                hovertemplate="<b>%{x}</b><br>Capital Invested: Rs. %{y:,.0f}<extra></extra>",
            )
        )
        fig_cat_bar.add_trace(
            go.Bar(
                name='Expected Profit',
                x=cat_summary['category'],
                y=cat_summary['Projected_Profit_PKR'],
                marker_color='#0D9488',
                marker_line_width=0,
                text=[f"Rs. {v/1000:,.0f}k" for v in cat_summary['Projected_Profit_PKR']],
                textposition='outside',
                textfont=dict(size=11, color='#0F766E'),
                hovertemplate="<b>%{x}</b><br>Expected Profit: Rs. %{y:,.0f}<extra></extra>",
            )
        )
        fig_cat_bar.update_layout(
            title=dict(text="Investment vs. Expected Profit by Category", font=dict(size=15, color='#0F172A'), x=0.02),
            barmode='group',
            bargap=0.28,
            bargroupgap=0.10,
            font=CHART_FONT,
            height=370,
            margin=dict(t=75, b=45, l=20, r=20),
            yaxis=dict(
                title=None,
                gridcolor='#E2E8F0',
                zeroline=False,
                tickprefix='Rs. ',
                rangemode='tozero',
            ),
            xaxis=dict(title=None, showgrid=False),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1.0, font=dict(size=12)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig_cat_bar, use_container_width=True)

    # -------------------------------------------------------------------------
    # ROW 2: Full-Width Horizontal Inventory Coverage Chart (No Cramped Labels!)
    # -------------------------------------------------------------------------
    cov_df = results_df.copy()
    cov_df['short_name'] = cov_df['product_name'].apply(lambda x: _short_name(x, 36))
    cov_df = cov_df.sort_values(by='Predicted_Demand_Horizon', ascending=True)

    fig_cov = go.Figure()
    fig_cov.add_trace(
        go.Bar(
            name='Current Stock in Hand',
            y=cov_df['short_name'],
            x=cov_df['current_stock_in_hand'],
            orientation='h',
            marker_color='#F59E0B',
            hovertemplate="<b>%{y}</b><br>Current Stock: %{x} units<extra></extra>",
        )
    )
    fig_cov.add_trace(
        go.Bar(
            name='Recommended Buy Qty',
            y=cov_df['short_name'],
            x=cov_df['Recommended_Purchase_Units'],
            orientation='h',
            marker_color='#1E3A8A',
            hovertemplate="<b>%{y}</b><br>Recommended Buy: %{x} units<extra></extra>",
        )
    )
    fig_cov.add_trace(
        go.Scatter(
            name='Forecasted Demand Target',
            y=cov_df['short_name'],
            x=cov_df['Predicted_Demand_Horizon'],
            mode='markers',
            marker=dict(symbol='diamond', size=10, color='#0D9488', line=dict(width=1.5, color='#FFFFFF')),
            hovertemplate="<b>%{y}</b><br>Forecasted Demand: %{x} units<extra></extra>",
        )
    )
    fig_cov.update_layout(
        title=dict(
            text="Inventory Coverage: Current Stock + Recommended Buy vs. Forecasted Demand",
            font=dict(size=15, color='#0F172A'),
            x=0.01,
        ),
        barmode='stack',
        font=CHART_FONT,
        height=max(460, len(cov_df) * 28 + 90),
        margin=dict(t=70, b=40, l=15, r=25),
        xaxis=dict(title="Units", gridcolor='#E2E8F0', zeroline=False),
        yaxis=dict(title=None, automargin=True),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1.0, font=dict(size=12)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(fig_cov, use_container_width=True)

    # -------------------------------------------------------------------------
    # ROW 3: Top Profit Contributors + Capital Efficiency Scatter
    # -------------------------------------------------------------------------
    bcol1, bcol2 = st.columns(2)

    with bcol1:
        top_df = active_df.sort_values(by='Projected_Profit_PKR', ascending=False).head(10).copy()
        top_df['short_name'] = top_df['product_name'].apply(lambda x: _short_name(x, 28))
        top_df = top_df.sort_values(by='Projected_Profit_PKR', ascending=True)

        fig_top = px.bar(
            top_df,
            x='Projected_Profit_PKR',
            y='short_name',
            color='category',
            orientation='h',
            color_discrete_map=CAT_COLORS,
            text=[f"Rs. {v:,.0f}" for v in top_df['Projected_Profit_PKR']],
            labels={'Projected_Profit_PKR': 'Projected Profit (PKR)', 'short_name': '', 'category': 'Category'},
        )
        fig_top.update_traces(
            textposition='outside',
            textfont=dict(size=10.5, color='#1E293B'),
            hovertemplate="<b>%{y}</b><br>Projected Profit: Rs. %{x:,.0f}<extra></extra>",
        )
        fig_top.update_layout(
            title=dict(text="Top Profit Contributors (PKR)", font=dict(size=15, color='#0F172A'), x=0.02),
            font=CHART_FONT,
            height=390,
            margin=dict(t=70, b=40, l=10, r=60),
            xaxis=dict(title="Projected Profit (PKR)", gridcolor='#E2E8F0', zeroline=False),
            yaxis=dict(title=None, automargin=True),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1.0, title=None, font=dict(size=11)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig_top, use_container_width=True)

    with bcol2:
        eff_df = active_df.copy()
        eff_df['ROI_Percent'] = (eff_df['Projected_Profit_PKR'] / eff_df['Allocated_Cost_PKR'].replace(0, np.nan) * 100).fillna(0).round(1)
        fig_scatter = px.scatter(
            eff_df,
            x='Allocated_Cost_PKR',
            y='Projected_Profit_PKR',
            size='Recommended_Purchase_Units',
            color='category',
            color_discrete_map=CAT_COLORS,
            hover_name='product_name',
            custom_data=['Recommended_Purchase_Units', 'ROI_Percent'],
            size_max=40,
            labels={
                'Allocated_Cost_PKR': 'Capital Spend (PKR)',
                'Projected_Profit_PKR': 'Projected Profit (PKR)',
                'category': 'Category',
            },
        )
        fig_scatter.update_traces(
            marker=dict(opacity=0.85, line=dict(width=1.2, color='#FFFFFF')),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Spend: Rs. %{x:,.0f}<br>"
                "Profit: Rs. %{y:,.0f}<br>"
                "Buy Qty: %{customdata[0]} units<br>"
                "Unit ROI: %{customdata[1]}%<extra></extra>"
            ),
        )
        fig_scatter.update_layout(
            title=dict(text="Investment Efficiency Matrix (Size = Buy Qty)", font=dict(size=15, color='#0F172A'), x=0.02),
            font=CHART_FONT,
            height=390,
            margin=dict(t=70, b=40, l=20, r=20),
            xaxis=dict(title="Capital Spend (PKR)", gridcolor='#E2E8F0', zeroline=False),
            yaxis=dict(title="Projected Profit (PKR)", gridcolor='#E2E8F0', zeroline=False),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1.0, title=None, font=dict(size=11)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
