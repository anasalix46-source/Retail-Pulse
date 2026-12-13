
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="RetailPulse",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_project():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

project = load_project()

model = project["model"]
features = project["features"]
df = project["predictions"].copy()
metrics = project["metrics"]

df["dt"] = pd.to_datetime(df["dt"])

st.title("📊 RetailPulse")
st.subheader("AI-Powered Retail Sales Prediction")

st.write(
    "Analyze retail sales and compare actual sales "
    "with Machine Learning predictions."
)

st.divider()

# Sidebar
st.sidebar.header("Dashboard Filters")

start_date = df["dt"].min().date()
end_date = df["dt"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(start_date, end_date),
    min_value=start_date,
    max_value=end_date
)

filtered_df = df.copy()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    filtered_df = filtered_df[
        (filtered_df["dt"].dt.date >= date_range[0]) &
        (filtered_df["dt"].dt.date <= date_range[1])
    ]

product_options = sorted(
    filtered_df["product_id"].unique().tolist()
)

selected_products = st.sidebar.multiselect(
    "Select Products",
    product_options
)

if selected_products:
    filtered_df = filtered_df[
        filtered_df["product_id"].isin(selected_products)
    ]

store_options = sorted(
    filtered_df["store_id"].unique().tolist()
)

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    store_options
)

if selected_stores:
    filtered_df = filtered_df[
        filtered_df["store_id"].isin(selected_stores)
    ]

# Overview
st.header("Sales Overview")

if filtered_df.empty:
    st.warning("No data available for selected filters.")

else:
    total_actual = filtered_df["sale_amount"].sum()
    total_predicted = filtered_df["predicted_sales"].sum()

    average_error = (
        filtered_df["sale_amount"] -
        filtered_df["predicted_sales"]
    ).abs().mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual Sales",
        f"{total_actual:,.2f}"
    )

    col2.metric(
        "Predicted Sales",
        f"{total_predicted:,.2f}"
    )

    col3.metric(
        "Average Prediction Error",
        f"{average_error:.3f}"
    )

    st.divider()

    # Actual vs predicted
    st.header("Actual vs Predicted Sales")

    daily_sales = (
        filtered_df.groupby("dt")[
            ["sale_amount", "predicted_sales"]
        ].sum().sort_index()
    )

    st.line_chart(daily_sales)

    st.divider()

    # Product performance
    st.header("Top 10 Products")

    product_sales = (
        filtered_df.groupby("product_id")[
            ["sale_amount", "predicted_sales"]
        ].sum().sort_values(
            "sale_amount", ascending=False
        ).head(10)
    )

    st.bar_chart(product_sales)

    st.divider()

    # Store performance
    st.header("Store Performance")

    store_sales = (
        filtered_df.groupby("store_id")[
            ["sale_amount", "predicted_sales"]
        ].sum().sort_values(
            "sale_amount", ascending=False
        ).head(10)
    )

    st.bar_chart(store_sales)

    st.divider()

    # Model evaluation
    st.header("Machine Learning Model Evaluation")

    m1, m2, m3 = st.columns(3)

    m1.metric("MAE", round(metrics["MAE"], 4))
    m2.metric("RMSE", round(metrics["RMSE"], 4))
    m3.metric("R2 Score", round(metrics["R2 Score"], 4))

    st.divider()

    # Prediction table
    st.header("Prediction Details")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction Results",
        data=csv_data,
        file_name="RetailPulse_Predictions.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "RetailPulse | AI & Machine Learning Project"
)
