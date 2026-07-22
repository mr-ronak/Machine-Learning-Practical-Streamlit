import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Correlation Matrix", page_icon="📊")

st.title("📊 Correlation Matrix & Heatmap")

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

# -----------------------------
# Numeric Dataset
# -----------------------------
numeric_df = df.select_dtypes(include="number")

st.subheader("Numeric Columns")

st.dataframe(numeric_df.head())

# -----------------------------
# Correlation Matrix
# -----------------------------
corr = numeric_df.corr()

st.subheader("Correlation Table")

st.dataframe(corr)

# -----------------------------
# Heatmap
# -----------------------------
st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    ax=ax
)

st.pyplot(fig)

# -----------------------------
# Select Column
# -----------------------------
st.subheader("Correlation with Selected Feature")

column = st.selectbox(
    "Select Column",
    numeric_df.columns
)

st.write(corr[column].sort_values(ascending=False))

# -----------------------------
# Strong Correlation
# -----------------------------
st.subheader("Highly Correlated Features")

threshold = st.slider(
    "Correlation Threshold",
    0.0,
    1.0,
    0.7,
    0.05
)

strong_corr = []

for i in corr.columns:
    for j in corr.columns:
        if i != j:
            value = corr.loc[i, j]

            if abs(value) >= threshold:
                strong_corr.append([i, j, round(value, 3)])

if strong_corr:

    result = pd.DataFrame(
        strong_corr,
        columns=[
            "Feature 1",
            "Feature 2",
            "Correlation"
        ]
    )

    result = result.drop_duplicates()

    st.dataframe(result)

else:
    st.info("No highly correlated features found.")

# -----------------------------
# Summary
# -----------------------------
st.divider()

col1, col2 = st.columns(2)

col1.metric("Numeric Features", len(numeric_df.columns))
col2.metric("Total Records", len(df))