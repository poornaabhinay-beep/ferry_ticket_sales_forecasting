import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Page Configuration
st.set_page_config(
    page_title="Toronto Island Ferry Demand Forecast",
    page_icon="⛴️",
    layout="wide"
)

st.title("⛴️ Short-Term Ferry Ticket Demand Forecasting & Decision Support System")
st.markdown("Predictive intelligence for **Toronto Island Park** ferry operations across **15-minute to 2-hour** horizons.")

# 2. Load Precomputed Forecast & Evaluation Data
@st.cache_data
def load_data():
    forecast_df = pd.read_csv('streamlit_forecast_data.csv', index_col='Timestamp', parse_dates=True)
    eval_df = pd.read_csv('model_evaluation_results.csv')
    return forecast_df, eval_df

df, eval_df = load_data()

# 3. Sidebar Controls (User Capabilities)
st.sidebar.header("⚙️ Forecast Controls")

target_label = st.sidebar.radio(
    "1. Select Ticket Metric:",
    ["Sales Count", "Redemption Count"]
)
prefix = "sales" if target_label == "Sales Count" else "redemp"

horizon = st.sidebar.selectbox(
    "2. Select Forecast Horizon:",
    ["15m", "30m", "1h", "2h"],
    index=0
)

model_choice = st.sidebar.selectbox(
    "3. Select Forecasting Model:",
    [
        "Non-Linear ML Regressor",
        "Linear Regression",
        "Seasonal Statistical",
        "Moving Avg",
        "Naive"
    ],
    index=0
)

show_ci = st.sidebar.checkbox("Show 90% Confidence Interval Band", value=True)

# Date & Time Window Selector
min_date = df.index.min().date()
max_date = df.index.max().date()

selected_date = st.sidebar.date_input(
    "4. Select Inspection Date:",
    value=max_date,
    min_value=min_date,
    max_value=max_date
)

days_window = st.sidebar.slider("Window Span (Days to Display):", min_value=1, max_value=7, value=2)

# Filter Data for Selected Date Window
start_dt = pd.Timestamp(selected_date) - pd.Timedelta(days=days_window - 1)
end_dt = pd.Timestamp(selected_date) + pd.Timedelta(hours=23, minutes=45)
view_df = df.loc[start_dt:end_dt].copy()

if view_df.empty:
    view_df = df.iloc[-192:] # Fallback to last 48 hours

# 4. Top KPI Metrics Row
st.subheader(f"📊 Key Performance Indicators ({target_label} — {horizon} Horizon)")

metric_row = eval_df[
    (eval_df['Target'] == ('Sales' if prefix == 'sales' else 'Redemptions')) &
    (eval_df['Horizon'] == horizon) &
    (eval_df['Model'] == model_choice)
].iloc[0]

# Operational Congestion Threshold (90th percentile of active demand = ~120 tickets / 15m)
actual_col = f"{prefix}_{horizon}_actual"
pred_col = f"{prefix}_{horizon}_{model_choice}"
lower_col = f"{prefix}_{horizon}_lower_90"
upper_col = f"{prefix}_{horizon}_upper_90"

peak_predicted = view_df[pred_col].max()
congestion_intervals = (view_df[pred_col] >= 100).sum()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Forecast Accuracy", f"{metric_row['Accuracy (%)']:.1f}%")
col2.metric("MAE (Tickets)", f"{metric_row['MAE']:.2f}")
col3.metric("RMSE (Tickets)", f"{metric_row['RMSE']:.2f}")
col4.metric("Peak Predicted (15m)", f"{int(peak_predicted)} tickets")
col5.metric("High-Demand Alerts (≥100)", f"{congestion_intervals} slots")

# Operational Decision Alert Banner
if peak_predicted >= 150:
    st.error(f"🚨 **HIGH CONGESTION ALERT:** Predicted surge up to **{int(peak_predicted)} tickets/15-min** in selected window. Recommend deploying supplemental ferry capacity and opening additional boarding gates.")
elif peak_predicted >= 80:
    st.warning(f"⚠️ **MODERATE DEMAND SURGE:** Predicted peak of **{int(peak_predicted)} tickets/15-min**. Maintain standard peak staffing.")
else:
    st.success(f"✅ **NORMAL OPERATIONS:** Predicted demand remains within standard capacity (max **{int(peak_predicted)} tickets/15-min**).")

# 5. Main Forecast Chart (Predicted vs Actual + 90% Confidence Band)
st.subheader(f"📈 Predicted vs. Actual {target_label} ({horizon} Ahead — {model_choice})")

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(view_df.index, view_df[actual_col], label="Actual Demand", color="#1f77b4", linewidth=1.8, alpha=0.85)
ax.plot(view_df.index, view_df[pred_col], label=f"Predicted ({model_choice})", color="#ff7f0e", linestyle="--", linewidth=1.8)

if show_ci:
    ax.fill_between(
        view_df.index,
        view_df[lower_col],
        view_df[upper_col],
        color="#ff7f0e",
        alpha=0.18,
        label="90% Prediction Interval (Uncertainty Band)"
    )

ax.axhline(100, color="red", linestyle=":", alpha=0.6, label="Congestion Threshold (100 tickets/15m)")
ax.set_ylabel("Tickets per 15-Min Interval")
ax.set_xlabel("Timestamp")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.25)
plt.tight_layout()
st.pyplot(fig)

# 6. Model Comparison & Horizon Drift Section
st.markdown("---")
left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.subheader("🏆 Model Comparison Table")
    target_eval = eval_df[eval_df['Target'] == ('Sales' if prefix == 'sales' else 'Redemptions')].copy()
    horizon_eval = target_eval[target_eval['Horizon'] == horizon][['Model', 'MAE', 'RMSE', 'MAPE (%)', 'Accuracy (%)']]
    st.dataframe(horizon_eval.reset_index(drop=True), use_container_width=True)

with right_col:
    st.subheader("📉 Error Drift Across Horizons (MAE)")
    pivot_mae = target_eval.pivot(index='Horizon', columns='Model', values='MAE').reindex(['15m', '30m', '1h', '2h'])
    st.line_chart(pivot_mae)

# 7. Recent Interval Data Table
with st.expander("🔍 View Raw Forecast vs. Actual Data Table"):
    display_cols = [actual_col, pred_col, lower_col, upper_col]
    st.dataframe(view_df[display_cols].tail(48).round(1), use_container_width=True)