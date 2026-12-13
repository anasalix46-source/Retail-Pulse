
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="RetailPulse",
    page_icon="📊",
    layout="wide"
)

st.title("RetailPulse")
st.subheader("Retail Sales Prediction Dashboard")

@st.cache_data
def load_project():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

project = load_project()

df = pd.DataFrame(project["dashboard_data"])
metrics = project["metrics"]

df["dt"] = pd.to_datetime(df["dt"], errors="coerce")

st.sidebar.header("Dashboard Filters")

min_date = df["dt"].min().date()
max_date = df["dt"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date)
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = df[
        (df["dt"].dt.date >= start_date) &
        (df["dt"].dt.date <= end_date)
    ].copy()
else:
    filtered = df.copy()

products = sorted(filtered["product_id"].dropna().unique().tolist())
stores = sorted(filtered["store_id"].dropna().unique().tolist())

selected_products = st.sidebar.multiselect(
    "Select Products",
    products
)

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    stores
)

if selected_products:
    filtered = filtered[
        filtered["product_id"].isin(selected_products)
    ]

if selected_stores:
    filtered = filtered[
        filtered["store_id"].isin(selected_stores)
    ]

if filtered.empty:
    st.warning("No records found for the selected filters.")
    st.stop()

# KPI SECTION
actual_total = filtered["actual_sales"].sum()
predicted_total = filtered["predicted_sales"].sum()

average_error = (
    filtered["actual_sales"] - filtered["predicted_sales"]
).abs().mean()

col1, col2, col3 = st.columns(3)

col1.metric("Actual Sales", f"{actual_total:,.2f}")
col2.metric("Predicted Sales", f"{predicted_total:,.2f}")
col3.metric("Average Prediction Error", f"{average_error:,.2f}")

st.divider()

# DAILY SALES CHART
st.subheader("Daily Actual vs Predicted Sales")

daily = filtered.groupby("dt")[
    ["actual_sales", "predicted_sales"]
].sum()

st.line_chart(daily, width="stretch")

# PRODUCT CHART
st.subheader("Top 10 Products by Actual Sales")

top_products = (
    filtered.groupby("product_id")["actual_sales"]
    .sum()
    .nlargest(10)
    .sort_values()
)

st.bar_chart(top_products, width="stretch")

# STORE CHART
st.subheader("Store Performance")

store_sales = (
    filtered.groupby("store_id")["actual_sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .sort_values()
)

st.bar_chart(store_sales, width="stretch")

# MODEL EVALUATION
st.divider()
st.subheader("Model Evaluation")

m1, m2, m3 = st.columns(3)

m1.metric("MAE", f"{metrics['eval_mae']:.4f}")
m2.metric("RMSE", f"{metrics['eval_rmse']:.4f}")
m3.metric("R2 Score", f"{metrics['eval_r2']:.4f}")

# PREDICTION TABLE
st.divider()
st.subheader("Prediction Details")

st.dataframe(
    filtered,
    width="stretch",
    hide_index=True
)

csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Prediction Results",
    data=csv_data,
    file_name="retailpulse_predictions.csv",
    mime="text/csv"
)

st.caption(
    "RetailPulse | Linear Regression | "
    "Historical retail sales evaluation dashboard"
)
