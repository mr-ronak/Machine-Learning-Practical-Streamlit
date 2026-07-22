import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Page Title
# -----------------------------
st.title("📈 Data Visualization")

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

# -----------------------------
# Display Dataset
# -----------------------------
with st.expander("View Dataset"):
    st.dataframe(df)

# -----------------------------
# Select Numeric Columns
# -----------------------------
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

st.sidebar.header("Chart Settings")

chart_type = st.sidebar.selectbox(
    "Select Chart Type",
    [
        "Line Chart",
        "Bar Chart",
        "Histogram",
        "Scatter Plot",
        "Box Plot"
    ]
)

# -----------------------------
# Line Chart
# -----------------------------
if chart_type == "Line Chart":

    x = st.sidebar.selectbox("X-Axis", numeric_columns)
    y = st.sidebar.selectbox("Y-Axis", numeric_columns, index=1)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(df[x], df[y], marker="o")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title("Line Chart")

    st.pyplot(fig)

# -----------------------------
# Bar Chart
# -----------------------------
elif chart_type == "Bar Chart":

    x = st.sidebar.selectbox("X-Axis", numeric_columns)
    y = st.sidebar.selectbox("Y-Axis", numeric_columns, index=1)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar(df[x], df[y])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title("Bar Chart")

    st.pyplot(fig)

# -----------------------------
# Histogram
# -----------------------------
elif chart_type == "Histogram":

    column = st.sidebar.selectbox("Column", numeric_columns)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.hist(df[column], bins=20)
    ax.set_title("Histogram")
    ax.set_xlabel(column)

    st.pyplot(fig)

# -----------------------------
# Scatter Plot
# -----------------------------
elif chart_type == "Scatter Plot":

    x = st.sidebar.selectbox("X-Axis", numeric_columns)
    y = st.sidebar.selectbox("Y-Axis", numeric_columns, index=1)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.scatter(df[x], df[y])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title("Scatter Plot")

    st.pyplot(fig)

# -----------------------------
# Box Plot
# -----------------------------
elif chart_type == "Box Plot":

    column = st.sidebar.selectbox("Column", numeric_columns)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.boxplot(df[column])

    ax.set_title("Box Plot")
    ax.set_ylabel(column)

    st.pyplot(fig)

# -----------------------------
# Dataset Summary
# -----------------------------
st.divider()

st.subheader("Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Missing Values", int(df.isnull().sum().sum()))