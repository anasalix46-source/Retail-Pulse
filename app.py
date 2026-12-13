
import streamlit as st
import pandas as pd
import pickle

# Page Configuration
st.set_page_config(
    page_title="RetailPulse | Sales Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load Model and Data
@st.cache_resource
def load_project():
    with open("model.pkl", "rb") as file:
        project = pickle.load(file)

    return project

project = load_project()

model = project["model"]
features = project["features"]
df = project["predictions"].copy()

# Data Preparation
df["dt"] = pd.to_datetime(df["dt"])
df["sale_amount"] = pd.to_numeric(df["sale_amount"])
df["predicted_sales"] = pd.to_numeric(df["predicted_sales"])
df["prediction_difference"] = pd.to_numeric(
    df["prediction_difference"]
)

# Header
st.title("📊 RetailPulse")
st.subheader("AI-Powered Retail Sales Intelligence Dashboard")

st.write(
    "Analyze historical retail sales, compare actual and predicted "
    "sales, and understand product and store performance."
)

st.divider()

# Sidebar Filters
st.sidebar.header("Dashboard Filters")

min_date = df["dt"].min().date()
max_date = df["dt"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

filtered_df = df.copy()

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    start_date, end_date = selected_dates

    filtered_df = filtered_df[
        (filtered_df["dt"].dt.date >= start_date) &
        (filtered_df["dt"].dt.date <= end_date)
    ]

products = sorted(filtered_df["product_id"].unique().tolist())

selected_products = st.sidebar.multiselect(
    "Select Products",
    options=products
)

if selected_products:
    filtered_df = filtered_df[
        filtered_df["product_id"].isin(selected_products)
    ]

stores = sorted(filtered_df["store_id"].unique().tolist())

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    options=stores
)

if selected_stores:
    filtered_df = filtered_df[
        filtered_df["store_id"].isin(selected_stores)
    ]

# Dashboard Metrics
st.header("Sales Overview")

if filtered_df.empty:
    st.warning("No records found for the selected filters.")

else:
    total_actual = filtered_df["sale_amount"].sum()
    total_predicted = filtered_df["predicted_sales"].sum()

    average_actual = filtered_df["sale_amount"].mean()
    average_error = (
        filtered_df["sale_amount"] -
        filtered_df["predicted_sales"]
    ).abs().mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Actual Sales",
        f"{total_actual:,.2f}"
    )

    col2.metric(
        "Total Predicted Sales",
        f"{total_predicted:,.2f}"
    )

    col3.metric(
        "Average Actual Sales",
        f"{average_actual:,.2f}"
    )

    col4.metric(
        "Average Prediction Error",
        f"{average_error:,.3f}"
    )

    st.divider()

    # Actual vs Predicted Sales
    st.header("Actual vs Predicted Sales")

    daily_sales = (
        filtered_df.groupby("dt")[
            ["sale_amount", "predicted_sales"]
        ]
        .sum()
        .sort_index()
    )

    st.line_chart(daily_sales)

    st.divider()

    # Product Analysis
    st.header("Product Performance")

    product_sales = (
        filtered_df.groupby("product_id")[
            ["sale_amount", "predicted_sales"]
        ]
        .sum()
        .sort_values("sale_amount", ascending=False)
        .head(10)
    )

    st.bar_chart(product_sales)

    st.divider()

    # Store Analysis
    st.header("Store Performance")

    store_sales = (
        filtered_df.groupby("store_id")[
            ["sale_amount", "predicted_sales"]
        ]
        .sum()
        .sort_values("sale_amount", ascending=False)
        .head(10)
    )

    st.bar_chart(store_sales)

    st.divider()

    # Prediction Results
    st.header("Prediction Details")

    st.dataframe(
        filtered_df[
            [
                "dt",
                "city_id",
                "store_id",
                "product_id",
                "sale_amount",
                "predicted_sales",
                "prediction_difference"
            ]
        ].sort_values("dt", ascending=False),
        use_container_width=True
    )

    # Download Results
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=csv_data,
        file_name="RetailPulse_Predictions.csv",
        mime="text/csv"
    )

# Footer
st.divider()

st.caption(
    "RetailPulse | Machine Learning Sales Prediction Project"
)
