import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="K-Means Clustering",
    page_icon="🎯"
)

st.title("🎯 K-Means Clustering")

# -------------------------------------
# Load Dataset
# -------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

# Replace ?? with NaN
df.replace("??", pd.NA, inplace=True)

# Convert numeric columns
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

numeric_columns = df.select_dtypes(include="number").columns

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].mean()
)

st.success("Dataset Loaded Successfully!")

st.subheader("Dataset Preview")

st.dataframe(df.head())

# -------------------------------------
# Select Features
# -------------------------------------

st.sidebar.header("K-Means Settings")

feature1 = st.sidebar.selectbox(
    "Feature 1",
    numeric_columns
)

feature2 = st.sidebar.selectbox(
    "Feature 2",
    numeric_columns,
    index=1
)

clusters = st.sidebar.slider(
    "Number of Clusters",
    2,
    10,
    3
)

# -------------------------------------
# Prepare Data
# -------------------------------------

X = df[[feature1, feature2]]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -------------------------------------
# Train Model
# -------------------------------------

model = KMeans(
    n_clusters=clusters,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(X_scaled)

# -------------------------------------
# Cluster Centers
# -------------------------------------

st.subheader("Cluster Centers")

centers = scaler.inverse_transform(model.cluster_centers_)

center_df = pd.DataFrame(
    centers,
    columns=[feature1, feature2]
)

st.dataframe(center_df)

# -------------------------------------
# Clustered Dataset
# -------------------------------------

st.subheader("Dataset with Cluster Labels")

st.dataframe(df)

# -------------------------------------
# Scatter Plot
# -------------------------------------

st.subheader("Cluster Visualization")

fig, ax = plt.subplots(figsize=(8,6))

scatter = ax.scatter(
    df[feature1],
    df[feature2],
    c=df["Cluster"]
)

ax.scatter(
    center_df[feature1],
    center_df[feature2],
    marker="X",
    s=250
)

ax.set_xlabel(feature1)

ax.set_ylabel(feature2)

ax.set_title("K-Means Clustering")

st.pyplot(fig)

# -------------------------------------
# Cluster Count
# -------------------------------------

st.subheader("Cluster Count")

st.dataframe(df["Cluster"].value_counts())