import streamlit as st
import pandas as pd
from pathlib import Path

st.title("📊 Dataset Analysis")

BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

st.subheader("Dataset")
st.dataframe(df)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", df.shape[0])
    st.metric("Columns", df.shape[1])

with col2:
    st.metric("Missing Values", df.isnull().sum().sum())
    st.metric("Duplicate Rows", df.duplicated().sum())

st.divider()

st.subheader("Column Names")
st.write(df.columns.tolist())

st.subheader("Data Types")
st.dataframe(df.dtypes)

st.subheader("Statistical Summary")
st.dataframe(df.describe())

st.subheader("Missing Values")
st.dataframe(df.isnull().sum().reset_index().rename(columns={"index":"Column",0:"Missing"}))

st.subheader("First 5 Rows")
st.dataframe(df.head())

st.subheader("Last 5 Rows")
st.dataframe(df.tail())