"""
================================================================================
   StockSense - Inventory Demand Forecasting & Optimization Dashboard
   A Third-Year B.Tech CSE (AIML) Capstone Project
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os
import sys

# Configure page setup (Wide layout, Dark Theme branding)
st.set_page_config(
    page_title="StockSense | Demand Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Sleek Modern Dark Styling
st.markdown("""
<style>
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"]:hover {
        border-color: #38bdf8;
        transition: all 0.3s ease;
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.6rem !important;
        font-weight: 700;
    }
    /* Section Header Badges */
    .section-badge {
        display: inline-block;
        padding: 4px 12px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #0369a1;
        color: #e0f2fe;
        margin-bottom: 8px;
    }
    /* Alert Banners */
    .reorder-alert {
        padding: 16px 20px;
        border-radius: 10px;
        background-color: rgba(239, 68, 68, 0.15);
        border: 1px solid #ef4444;
        color: #fca5a5;
        font-weight: 600;
        margin: 12px 0px;
    }
    .stock-ok-alert {
        padding: 16px 20px;
        border-radius: 10px;
        background-color: rgba(34, 197, 94, 0.15);
        border: 1px solid #22c55e;
        color: #86efac;
        font-weight: 600;
        margin: 12px 0px;
    }
    /* Formulas Box */
    .formula-card {
        background-color: #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 14px 18px;
        border-radius: 6px;
        font-family: monospace;
        color: #cbd5e1;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader import load_raw_data
from src.forecasting_engine import generate_future_forecast
from src.inventory_optimizer import calculate_inventory_parameters, simulate_stock_depletion


@st.cache_data(show_spinner=False)
def load_cached_eda():
    """Load precomputed aggregations for instant dashboard rendering."""
    cache_path = os.path.join("models", "eda_cache.joblib")
    if os.path.exists(cache_path):
        return joblib.load(cache_path)
    return None


@st.cache_data(show_spinner=False)
def load_cached_raw_data():
    """Load train.csv for store-item specific queries."""
    if os.path.exists("train.csv"):
        return load_raw_data("train.csv")
    return None


@st.cache_data(show_spinner=False)
def load_model_evaluation_data():
    """Load model metrics and feature importance artifacts."""
    metrics_path = os.path.join("models", "model_metrics.json")
    meta_path = os.path.join("models", "feature_metadata.json")
    preds_path = os.path.join("models", "test_predictions_sample.csv")
    
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else None
    metadata = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    preds = pd.read_csv(preds_path) if os.path.exists(preds_path) else None
    
    return metrics, metadata, preds


# ------------------------------------------------------------------------------
# Sidebar Navigation
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📦 **StockSense**")
    st.caption("Inventory Demand Forecasting & Optimization System")
    st.markdown("---")
    
    navigation = st.radio(
        "Navigation Menu",
        options=[
            "📊 Overview & Sales Analysis",
            "🧠 Model Performance",
            "🔮 Demand Forecasting",
            "📋 Inventory Optimization"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ **System Status**")
    
    # Check if models exist
    models_ready = os.path.exists(os.path.join("models", "best_model.joblib"))
    if models_ready:
        st.success("● Pipeline Status: Active")
        metrics, metadata, _ = load_model_evaluation_data()
        best_name = metadata.get("best_model_name", "XGBoost") if metadata else "XGBoost"
        st.info(f"🏆 Champion: **{best_name}**")
    else:
        st.error("● Models Not Found")
        st.warning("Please run `python train_pipeline.py` first.")
        
    st.markdown("---")
    st.markdown(
        """
        <div style="font-size:0.75rem; color:#64748b; line-height:1.4;">
        <b>StockSense v1.0</b><br>
        B.Tech CSE AIML Project (Sem 5)<br>
        Leakage-Safe Chronological Split<br>
        Models: LR, RF, XGBoost
        </div>
        """,
        unsafe_allow_html=True
    )


# ------------------------------------------------------------------------------
# SECTION 1: OVERVIEW & SALES ANALYSIS
# ------------------------------------------------------------------------------
if navigation == "📊 Overview & Sales Analysis":
    st.markdown('<span class="section-badge">EXPLORATORY DATA ANALYSIS</span>', unsafe_allow_html=True)
    st.title("📊 Dataset Overview & Historical Sales Analysis")
    st.markdown(
        "Exploratory profiling of 5-year retail sales data across **10 retail stores** "
        "and **50 items** (2013-01-01 to 2017-12-31)."
    )
    
    eda_data = load_cached_eda()
    
    if eda_data is None:
        st.warning("Precomputed EDA cache not found. Running live data loader...")
        raw_df = load_cached_raw_data()
        from src.data_loader import get_dataset_summary, get_aggregated_trends
        summary = get_dataset_summary(raw_df)
        eda_data = get_aggregated_trends(raw_df)
        eda_data["dataset_summary"] = summary
    else:
        summary = eda_data["dataset_summary"]

    # Top KPI Metrics Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Records", f"{summary['total_records']:,}")
    with c2:
        st.metric("Date Span", f"{summary['total_days']} Days", "5 Full Years")
    with c3:
        st.metric("Retail Stores", summary['total_stores'])
    with c4:
        st.metric("Unique Items", summary['total_items'])
    with c5:
        st.metric("Avg Daily Units/Item", f"{summary['mean_sales']:.1f}", f"σ = {summary['std_sales']:.1f}")

    st.markdown("---")

    # Tabs for Visualizations
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Time Series Trends",
        "🏪 Store-wise Performance",
        "🏷️ Item-wise Analysis",
        "🗓️ Weekly Seasonality & Distribution"
    ])

    with tab1:
        st.subheader("Daily Total Sales Trend (2013 - 2017)")
        daily_df = eda_data["daily_sales"]
        
        fig_daily = px.line(
            daily_df,
            x="date",
            y="total_sales",
            title="Aggregated Daily Units Sold Across All Stores & Items",
            labels={"date": "Date", "total_sales": "Total Units Sold"},
            template="plotly_dark",
            color_discrete_sequence=["#38bdf8"]
        )
        fig_daily.update_layout(
            height=400,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_daily, use_container_width=True)

        st.subheader("Monthly Sales Aggregation (Year-over-Year Seasonality)")
        monthly_df = eda_data["monthly_sales"]
        fig_monthly = px.bar(
            monthly_df,
            x="year_month",
            y="total_sales",
            title="Monthly Sales Volume Showing Strong Summer Peaks (June-July)",
            labels={"year_month": "Year-Month", "total_sales": "Total Sales"},
            template="plotly_dark",
            color="total_sales",
            color_continuous_scale="Viridis"
        )
        fig_monthly.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_monthly, use_container_width=True)

    with tab2:
        st.subheader("Store-Level Sales Comparison")
        store_df = eda_data["store_summary"].copy()
        store_df["store_name"] = "Store " + store_df["store"].astype(str)
        
        col_s1, col_s2 = st.columns([3, 2])
        with col_s1:
            fig_store = px.bar(
                store_df,
                x="store_name",
                y="total_sales",
                color="mean_daily_sales",
                title="Total Revenue Volume by Store Identifier",
                labels={"store_name": "Store", "total_sales": "Total Sales Volume", "mean_daily_sales": "Mean Daily"},
                template="plotly_dark",
                color_continuous_scale="Teal"
            )
            fig_store.update_layout(height=380)
            st.plotly_chart(fig_store, use_container_width=True)
            
        with col_s2:
            st.markdown("#### Store Ranking Table")
            display_store = store_df[["store_name", "total_sales", "mean_daily_sales", "std_sales"]].copy()
            display_store.columns = ["Store", "Total Units", "Daily Avg", "Daily Std Dev"]
            display_store["Total Units"] = display_store["Total Units"].apply(lambda v: f"{int(v):,}")
            display_store["Daily Avg"] = display_store["Daily Avg"].apply(lambda v: f"{v:.1f}")
            display_store["Daily Std Dev"] = display_store["Daily Std Dev"].apply(lambda v: f"{v:.1f}")
            st.dataframe(display_store, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Product / Item-wise Sales Distribution")
        item_df = eda_data["item_summary"].copy()
        
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.markdown("#### 🏆 Top 10 Best Selling Items")
            top10 = item_df.head(10).copy()
            top10["item_label"] = "Item " + top10["item"].astype(str)
            fig_top10 = px.bar(
                top10,
                x="total_sales",
                y="item_label",
                orientation="h",
                template="plotly_dark",
                color="total_sales",
                color_continuous_scale="Greens"
            )
            fig_top10.update_layout(yaxis=dict(autorange="reversed"), height=350, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_top10, use_container_width=True)
            
        with col_i2:
            st.markdown("#### ⚠️ Bottom 10 Low Volume Items")
            bottom10 = item_df.tail(10).copy()
            bottom10["item_label"] = "Item " + bottom10["item"].astype(str)
            fig_bottom10 = px.bar(
                bottom10,
                x="total_sales",
                y="item_label",
                orientation="h",
                template="plotly_dark",
                color="total_sales",
                color_continuous_scale="Reds"
            )
            fig_bottom10.update_layout(yaxis=dict(autorange="reversed"), height=350, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_bottom10, use_container_width=True)

    with tab4:
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.subheader("Day of Week Sales Pattern")
            dow_df = eda_data["dow_summary"]
            fig_dow = px.bar(
                dow_df,
                x="day_name",
                y="mean_sales",
                title="Average Units Sold by Day of Week (Weekend Peak)",
                labels={"day_name": "Day", "mean_sales": "Average Units per Day"},
                template="plotly_dark",
                color="mean_sales",
                color_continuous_scale="Blues"
            )
            fig_dow.update_layout(height=350)
            st.plotly_chart(fig_dow, use_container_width=True)
            
        with col_w2:
            st.subheader("Daily Sales Distribution")
            raw_df = load_cached_raw_data()
            sample_sales = raw_df["sales"].sample(50000, random_state=42)
            fig_hist = px.histogram(
                sample_sales,
                nbins=50,
                title="Sales Frequency Histogram (Mean: 52.25 | Median: 47)",
                labels={"value": "Units Sold"},
                template="plotly_dark",
                color_discrete_sequence=["#a855f7"]
            )
            fig_hist.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)


# ------------------------------------------------------------------------------
# SECTION 2: MODEL PERFORMANCE & BENCHMARKING
# ------------------------------------------------------------------------------
elif navigation == "🧠 Model Performance":
    st.markdown('<span class="section-badge">MACHINE LEARNING EVALUATION</span>', unsafe_allow_html=True)
    st.title("🧠 Model Performance & Benchmark Comparison")
    st.markdown(
        "Evaluation of **Linear Regression**, **Random Forest**, and **XGBoost** alongside a "
        "**Seasonal Naive (Lag-7)** baseline on an untouched **2017 chronological test set** (182,500 rows)."
    )

    metrics, metadata, preds_sample = load_model_evaluation_data()
    
    if metrics is None:
        st.error("Model artifacts not found in `models/`. Please execute `python train_pipeline.py` first.")
    else:
        # Comparison Table
        st.subheader("📋 Regression Evaluation Metrics (Test Set 2017)")
        
        comparison_rows = []
        for name, m in metrics.items():
            is_champion = (name == metadata.get("best_model_name"))
            comparison_rows.append({
                "Model Architecture": f"🏆 {name} (Champion)" if is_champion else name,
                "MAE (Units)": f"{m['mae']:.3f}",
                "RMSE (Units)": f"{m['rmse']:.3f}",
                "R² Score": f"{m['r2']:.4f}",
                "WAPE (%)": f"{m['wape_pct']:.2f}%",
                "Status": "Champion Model" if is_champion else ("Baseline Benchmark" if "Naive" in name else "Candidate Model")
            })
            
        comp_df = pd.DataFrame(comparison_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # Visual Comparison Bar Charts
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.subheader("Root Mean Squared Error (RMSE) Comparison")
            rmse_df = pd.DataFrame({
                "Model": list(metrics.keys()),
                "RMSE": [m["rmse"] for m in metrics.values()]
            }).sort_values("RMSE", ascending=True)
            
            fig_rmse = px.bar(
                rmse_df,
                x="Model",
                y="RMSE",
                text="RMSE",
                title="RMSE by Model (Lower is Better)",
                template="plotly_dark",
                color="RMSE",
                color_continuous_scale="Teal_r"
            )
            fig_rmse.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_rmse.update_layout(height=350)
            st.plotly_chart(fig_rmse, use_container_width=True)

        with c_m2:
            st.subheader("Variance Explained (R² Score) Comparison")
            r2_df = pd.DataFrame({
                "Model": list(metrics.keys()),
                "R2": [m["r2"] for m in metrics.values()]
            }).sort_values("R2", ascending=False)
            
            fig_r2 = px.bar(
                r2_df,
                x="Model",
                y="R2",
                text="R2",
                title="R² Score by Model (Higher is Better)",
                template="plotly_dark",
                color="R2",
                color_continuous_scale="Blues"
            )
            fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_r2.update_layout(height=350)
            st.plotly_chart(fig_r2, use_container_width=True)

        st.markdown("---")

        # Feature Importance Analysis
        st.subheader("🔍 Feature Importance Analysis (XGBoost vs Random Forest)")
        xgb_fi = metadata.get("xgb_feature_importance", {})
        rf_fi = metadata.get("rf_feature_importance", {})
        
        if xgb_fi:
            fi_df = pd.DataFrame({
                "Feature": list(xgb_fi.keys()),
                "XGBoost Importance": list(xgb_fi.values()),
                "Random Forest Importance": [rf_fi.get(k, 0.0) for k in xgb_fi.keys()]
            }).sort_values("XGBoost Importance", ascending=True)
            
            fig_fi = px.bar(
                fi_df,
                y="Feature",
                x=["XGBoost Importance", "Random Forest Importance"],
                barmode="group",
                title="Relative Feature Weights in Predicting Next-Day Retail Sales",
                template="plotly_dark",
                color_discrete_sequence=["#38bdf8", "#34d399"]
            )
            fig_fi.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_fi, use_container_width=True)
            st.caption("ℹ️ Notice that **lag_7** (same day last week) and **item_avg** / **rolling_mean_7** carry high predictive weight, capturing weekly seasonality and item popularity.")

        # Out-of-sample Test Actual vs Predicted Series Plot
        if preds_sample is not None:
            st.markdown("---")
            st.subheader("🎯 Out-of-Sample Actual vs. Predicted Sales (Store 1, Item 1 in 2017)")
            s1i1_preds = preds_sample[(preds_sample["store"] == 1) & (preds_sample["item"] == 1)].tail(90).copy()
            
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(
                x=s1i1_preds["date"],
                y=s1i1_preds["sales"],
                name="Actual Sales (True Ground Truth)",
                line=dict(color="#94a3b8", width=1.5),
                mode="lines+markers"
            ))
            fig_pred.add_trace(go.Scatter(
                x=s1i1_preds["date"],
                y=s1i1_preds["pred_xgboost"],
                name="XGBoost Prediction",
                line=dict(color="#38bdf8", width=2.5)
            ))
            fig_pred.add_trace(go.Scatter(
                x=s1i1_preds["date"],
                y=s1i1_preds["pred_linear_regression"],
                name="Linear Regression",
                line=dict(color="#f59e0b", width=1.5, dash="dot")
            ))
            fig_pred.update_layout(
                title="Chronological Test Window (Final 90 Days of 2017 - No Data Leakage)",
                xaxis_title="Date",
                yaxis_title="Units Sold",
                template="plotly_dark",
                height=400,
                hovermode="x unified"
            )
            st.plotly_chart(fig_pred, use_container_width=True)


# ------------------------------------------------------------------------------
# SECTION 3: DEMAND FORECASTING
# ------------------------------------------------------------------------------
elif navigation == "🔮 Demand Forecasting":
    st.markdown('<span class="section-badge">INTERACTIVE PREDICTION</span>', unsafe_allow_html=True)
    st.title("🔮 Future Demand Forecasting Engine")
    st.markdown(
        "Generate multi-step, leakage-free sales forecasts for any **Store** and **Item** "
        "over a **7-day** or **30-day** horizon using the trained champion model."
    )

    raw_df = load_cached_raw_data()
    
    if raw_df is None or not os.path.exists(os.path.join("models", "best_model.joblib")):
        st.error("Dataset or trained model not found. Please ensure `train.csv` and `models/best_model.joblib` exist.")
    else:
        # Forecast Controls Box
        with st.container():
            col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([2, 2, 2, 2])
            with col_ctrl1:
                selected_store = st.selectbox("Select Store", options=list(range(1, 11)), index=0, format_func=lambda x: f"Store {x}")
            with col_ctrl2:
                selected_item = st.selectbox("Select Item", options=list(range(1, 51)), index=0, format_func=lambda x: f"Item {x}")
            with col_ctrl3:
                selected_horizon = st.radio("Forecast Horizon", options=[7, 30], index=1, format_func=lambda x: f"{x} Days Ahead", horizontal=True)
            with col_ctrl4:
                st.write("")
                st.write("")
                run_forecast_btn = st.button("🚀 Generate Forecast", use_container_width=True, type="primary")

        # Run forecast
        with st.spinner("Computing recursive multi-step forecast..."):
            forecast_result = generate_future_forecast(
                raw_df,
                store_id=selected_store,
                item_id=selected_item,
                horizon_days=selected_horizon,
                models_dir="models"
            )
            
        f_df = forecast_result["forecast_df"]
        hist_df = forecast_result["recent_history"]
        
        st.markdown("---")
        
        # Metric Tiles for the Forecast
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Forecast Demand", f"{forecast_result['total_forecast']:,.0f} Units", f"Over {selected_horizon} Days")
        with m2:
            st.metric("Daily Avg Demand", f"{forecast_result['daily_avg_forecast']:.1f} Units/Day")
        with m3:
            peak_day = f_df.loc[f_df['predicted_sales'].idxmax()]
            st.metric("Peak Day Demand", f"{peak_day['predicted_sales']:.0f} Units", f"{peak_day['date'].strftime('%b %d')} ({peak_day['day_of_week']})")
        with m4:
            min_day = f_df.loc[f_df['predicted_sales'].idxmin()]
            st.metric("Lowest Day Demand", f"{min_day['predicted_sales']:.0f} Units", f"{min_day['date'].strftime('%b %d')} ({min_day['day_of_week']})")

        # Interactive Forecast Chart
        st.subheader(f"📈 Predicted Sales Horizon (Store {selected_store}, Item {selected_item})")
        
        fig_fc = go.Figure()
        
        # Recent Historical Line
        fig_fc.add_trace(go.Scatter(
            x=hist_df["date"],
            y=hist_df["sales"],
            name="Recent Historical Sales (Last 60 Days)",
            line=dict(color="#64748b", width=1.5),
            mode="lines"
        ))
        
        # Upper Bound (Shaded Area)
        fig_fc.add_trace(go.Scatter(
            x=f_df["date"],
            y=f_df["upper_bound"],
            line=dict(width=0),
            showlegend=False,
            name="Upper 95% Bound",
            hoverinfo="skip"
        ))
        
        # Lower Bound with fill to upper bound
        fig_fc.add_trace(go.Scatter(
            x=f_df["date"],
            y=f_df["lower_bound"],
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.15)",
            line=dict(width=0),
            name="95% Prediction Interval",
            hoverinfo="skip"
        ))
        
        # Forecast Mean Line
        fig_fc.add_trace(go.Scatter(
            x=f_df["date"],
            y=f_df["predicted_sales"],
            name="Forecasted Daily Demand",
            line=dict(color="#38bdf8", width=3),
            mode="lines+markers"
        ))
        
        fig_fc.update_layout(
            title=f"Forecast from {f_df['date'].min().strftime('%Y-%m-%d')} to {f_df['date'].max().strftime('%Y-%m-%d')}",
            xaxis_title="Date",
            yaxis_title="Units Sold",
            template="plotly_dark",
            height=430,
            hovermode="x unified"
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        # Forecast Data Table & Export
        st.subheader("📋 Forecast Breakdown Table")
        
        col_t1, col_t2 = st.columns([3, 1])
        with col_t1:
            st.markdown(f"Detailed daily predicted sales with uncertainty bounds for **Store {selected_store}, Item {selected_item}**.")
        with col_t2:
            csv_export = f_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Forecast CSV",
                data=csv_export,
                file_name=f"forecast_store{selected_store}_item{selected_item}_{selected_horizon}d.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        display_fdf = f_df.copy()
        display_fdf["date"] = display_fdf["date"].dt.strftime("%Y-%m-%d")
        display_fdf.columns = ["Date", "Forecasted Sales (Units)", "Lower Bound (95%)", "Upper Bound (95%)", "Day of Week"]
        st.dataframe(display_fdf, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# SECTION 4: INVENTORY OPTIMIZATION
# ------------------------------------------------------------------------------
elif navigation == "📋 Inventory Optimization":
    st.markdown('<span class="section-badge">DECISION SUPPORT SYSTEM</span>', unsafe_allow_html=True)
    st.title("📋 Inventory Optimization & Replenishment Policy")
    st.markdown(
        "Converts machine learning demand forecasts into actionable inventory replenishment decisions: "
        "calculates **Lead Time Demand**, **Safety Stock**, **Reorder Point (ROP)**, and **Suggested Order Quantity**."
    )

    raw_df = load_cached_raw_data()
    
    if raw_df is None or not os.path.exists(os.path.join("models", "best_model.joblib")):
        st.error("Dataset or trained model not found. Please train models first.")
    else:
        # Configuration Row
        col_inv_left, col_inv_right = st.columns([1, 2])
        
        with col_inv_left:
            st.markdown("### 🛠️ **Inventory Parameters**")
            store_sel = st.selectbox("Target Store", options=list(range(1, 11)), index=0, format_func=lambda x: f"Store {x}")
            item_sel = st.selectbox("Target Item", options=list(range(1, 51)), index=0, format_func=lambda x: f"Item {x}")
            
            st.markdown("#### **Operational Assumptions**")
            current_stock = st.number_input("Current Stock On Hand (Units)", min_value=0, max_value=5000, value=120, step=10)
            lead_time = st.slider("Supplier Lead Time (Days)", min_value=1, max_value=21, value=7)
            service_level = st.selectbox("Desired Cycle Service Level", options=["90%", "95%", "98%", "99%"], index=1)
            review_period = st.slider("Replenishment Review Period (Days)", min_value=1, max_value=14, value=7)
            
            with st.expander("💰 Cost Assumptions (Optional for EOQ)"):
                order_cost = st.number_input("Purchase Order Cost ($/order)", min_value=5.0, max_value=200.0, value=25.0, step=5.0)
                holding_cost = st.number_input("Annual Holding Cost ($/unit/year)", min_value=0.5, max_value=50.0, value=3.0, step=0.5)

        # Generate 30-day forecast to drive inventory calculation
        with st.spinner("Calculating optimal replenishment levels..."):
            forecast_res = generate_future_forecast(
                raw_df,
                store_id=store_sel,
                item_id=item_sel,
                horizon_days=30,
                models_dir="models"
            )
            forecast_series = forecast_res["forecast_df"]["predicted_sales"]
            
            inv_res = calculate_inventory_parameters(
                forecast_series=forecast_series,
                current_stock=current_stock,
                lead_time_days=lead_time,
                service_level=service_level,
                review_period_days=review_period,
                unit_order_cost=order_cost,
                annual_holding_cost=holding_cost
            )

        with col_inv_right:
            st.markdown("### 📊 **Replenishment Decision & Policy**")
            
            # Dynamic Alert Banner
            if inv_res["is_reorder_needed"]:
                st.markdown(
                    f"""
                    <div class="reorder-alert">
                        🚨 <b>ACTION REQUIRED: REORDER NEEDED</b><br>
                        Current inventory (<b>{inv_res['current_stock']:.0f} units</b>) has dropped below or reached 
                        the Reorder Point (<b>{inv_res['reorder_point']:.0f} units</b>).<br>
                        👉 <b>Recommended Purchase Order: {inv_res['recommended_order_qty']:,} Units</b> to restore target stock.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="stock-ok-alert">
                        ✅ <b>STOCK LEVEL HEALTHY</b><br>
                        Current inventory (<b>{inv_res['current_stock']:.0f} units</b>) is above the Reorder Point 
                        (<b>{inv_res['reorder_point']:.0f} units</b>).<br>
                        Estimated supply buffer: <b>{inv_res['days_of_supply']} Days</b> before replenishment is triggered.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Core Metric Tiles
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("Lead Time Demand", f"{inv_res['lead_time_demand']:.0f} Units", f"Over {lead_time} Days")
            with k2:
                st.metric("Safety Stock (SS)", f"{inv_res['safety_stock']:.0f} Units", f"z = {inv_res['z_score']}")
            with k3:
                st.metric("Reorder Point (ROP)", f"{inv_res['reorder_point']:.0f} Units", "Trigger Threshold")
            with k4:
                st.metric("Suggested Order", f"{inv_res['recommended_order_qty']} Units", "To Target Position")

            st.markdown("---")

            # Depletion Simulation Chart
            st.subheader("📉 30-Day Inventory Depletion & Safety Boundary")
            sim_df = simulate_stock_depletion(
                current_stock=current_stock,
                forecast_series=forecast_series,
                reorder_point=inv_res["reorder_point"],
                safety_stock=inv_res["safety_stock"],
                lead_time_days=lead_time
            )
            
            fig_sim = go.Figure()
            # Projected Stock Line
            fig_sim.add_trace(go.Scatter(
                x=sim_df["day"],
                y=sim_df["projected_stock"],
                name="Projected Inventory On-Hand",
                line=dict(color="#38bdf8", width=3),
                mode="lines+markers"
            ))
            # Reorder Point (ROP) Threshold
            fig_sim.add_trace(go.Scatter(
                x=sim_df["day"],
                y=sim_df["reorder_point"],
                name="Reorder Point (ROP Threshold)",
                line=dict(color="#f59e0b", width=2, dash="dash"),
                mode="lines"
            ))
            # Safety Stock Boundary
            fig_sim.add_trace(go.Scatter(
                x=sim_df["day"],
                y=sim_df["safety_stock"],
                name="Safety Stock (Buffer Floor)",
                line=dict(color="#ef4444", width=2, dash="dot"),
                mode="lines"
            ))
            fig_sim.update_layout(
                xaxis_title="Simulation Day",
                yaxis_title="Inventory Units",
                template="plotly_dark",
                height=350,
                hovermode="x unified"
            )
            st.plotly_chart(fig_sim, use_container_width=True)

        st.markdown("---")

        # Mathematical Formulation Card
        st.subheader("📐 Mathematical Formulation Reference")
        c_f1, c_f2 = st.columns(2)
        with c_f1:
            st.markdown(
                """
                <div class="formula-card">
                <b>1. Lead Time Demand (LTD):</b><br>
                LTD = ∑<sub>t=1</sub><sup>L</sup> d̂<sub>t</sub><br><br>
                <b>2. Safety Stock (SS):</b><br>
                SS = z × σ<sub>d</sub> × √L<br>
                <i>where z is service level critical factor and σ<sub>d</sub> is daily forecast uncertainty.</i>
                </div>
                """,
                unsafe_allow_html=True
            )
        with c_f2:
            st.markdown(
                """
                <div class="formula-card">
                <b>3. Reorder Point (ROP):</b><br>
                ROP = Lead Time Demand + Safety Stock<br><br>
                <b>4. Target Stock & Order Quantity:</b><br>
                Target Stock S = Forecast(L + R) + Safety Stock<br>
                Suggested Order Q = max(0, ⌈Target Stock - Current Stock⌉)
                </div>
                """,
                unsafe_allow_html=True
            )

        # Economic Order Quantity Card
        with st.expander("💡 Economic Order Quantity (EOQ) Reference Breakdown"):
            st.markdown(
                f"""
                - **Estimated Annual Demand:** `{inv_res['annual_demand_est']:,.0f} units/year`
                - **Fixed Order Cost (S):** `${order_cost:.2f} per order`
                - **Unit Holding Cost (H):** `${holding_cost:.2f} per unit/year`
                - **Optimal Economic Batch (EOQ):** `√((2 × D × S) / H) =` **`{inv_res['eoq']} units`**
                """
            )

# ------------------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 10px;">
    StockSense: Inventory Demand Forecasting & Optimization System &bull; 
    Third-Year B.Tech CSE (AIML) &bull; Built with Python, Scikit-learn, XGBoost & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
