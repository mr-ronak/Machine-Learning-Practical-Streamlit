import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Data Cleaning", page_icon="🧹")

st.title("🧹 Data Cleaning")

# Load Dataset
BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

# -----------------------------
# Original Dataset
# -----------------------------
st.subheader("Original Dataset")

st.dataframe(df)

st.divider()

# -----------------------------
# Shape
# -----------------------------
st.subheader("Dataset Shape")

col1, col2 = st.columns(2)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])

st.divider()

# -----------------------------
# Missing Values
# -----------------------------
st.subheader("Missing Values")

missing = df.isnull().sum()

st.dataframe(missing)

st.divider()

# -----------------------------
# Duplicate Rows
# -----------------------------
st.subheader("Duplicate Rows")

duplicates = df.duplicated().sum()

st.write("Total Duplicate Rows :", duplicates)

st.divider()

# -----------------------------
# Cleaning Options
# -----------------------------
st.subheader("Cleaning Operations")

option = st.selectbox(
    "Select Cleaning Operation",
    [
        "None",
        "Remove Duplicate Rows",
        "Fill Missing Values",
        "Drop Missing Values"
    ]
)

cleaned_df = df.copy()

if option == "Remove Duplicate Rows":

    cleaned_df = cleaned_df.drop_duplicates()

    st.success("Duplicate Rows Removed Successfully!")

elif option == "Fill Missing Values":

    numeric_cols = cleaned_df.select_dtypes(include="number").columns

    cleaned_df[numeric_cols] = cleaned_df[numeric_cols].fillna(cleaned_df[numeric_cols].mean())

    st.success("Missing Values Filled Using Mean!")

elif option == "Drop Missing Values":

    cleaned_df = cleaned_df.dropna()

    st.success("Rows with Missing Values Removed!")

st.divider()

# -----------------------------
# Cleaned Dataset
# -----------------------------
st.subheader("Cleaned Dataset")

st.dataframe(cleaned_df)

st.divider()

# -----------------------------
# Updated Shape
# -----------------------------
st.subheader("Updated Dataset Shape")

col1, col2 = st.columns(2)

col1.metric("Rows", cleaned_df.shape[0])
col2.metric("Columns", cleaned_df.shape[1])

st.divider()

# -----------------------------
# Download Dataset
# -----------------------------
csv = cleaned_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Cleaned Dataset",
    data=csv,
    file_name="Cleaned_Toyota.csv",
    mime="text/csv"
)