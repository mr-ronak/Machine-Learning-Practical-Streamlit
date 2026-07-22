import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Logistic Regression",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Logistic Regression Classification")

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

# Replace ?? with NaN
df.replace("??", pd.NA, inplace=True)

# Convert numeric columns
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

numeric_cols = df.select_dtypes(include="number").columns

# Fill missing values
df[numeric_cols] = df[numeric_cols].fillna(
    df[numeric_cols].mean()
)

# -----------------------------
# Create Target
# -----------------------------
median_price = df["Price"].median()

df["Price_Category"] = df["Price"].apply(
    lambda x: "High" if x >= median_price else "Low"
)

st.success("Dataset Loaded Successfully!")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# Feature Selection
# -----------------------------
st.sidebar.header("Model Settings")

features = st.sidebar.multiselect(
    "Select Features",
    numeric_cols,
    default=["Age", "KM", "HP"]
)

if len(features) == 0:
    st.warning("Please select at least one feature.")
    st.stop()

X = df[features]
y = df["Price_Category"]

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

# -----------------------------
# Results
# -----------------------------
st.subheader("Model Accuracy")

st.metric("Accuracy", f"{accuracy*100:.2f}%")

# -----------------------------
# Confusion Matrix
# -----------------------------
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, prediction)

st.dataframe(
    pd.DataFrame(
        cm,
        index=["Actual High", "Actual Low"],
        columns=["Pred High", "Pred Low"]
    )
)

# -----------------------------
# Classification Report
# -----------------------------
st.subheader("Classification Report")

report = classification_report(
    y_test,
    prediction,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())

# -----------------------------
# Feature Importance
# -----------------------------
st.subheader("Feature Coefficients")

coef_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_[0]
})

st.dataframe(coef_df)

# -----------------------------
# Manual Prediction
# -----------------------------
st.subheader("Predict Price Category")

user_input = []

cols = st.columns(len(features))

for i, feature in enumerate(features):
    with cols[i]:
        value = st.number_input(
            feature,
            float(df[feature].min()),
            float(df[feature].max()),
            float(df[feature].mean())
        )
        user_input.append(value)

if st.button("Predict"):

    result = model.predict([user_input])[0]

    st.success(f"Predicted Category : {result}")