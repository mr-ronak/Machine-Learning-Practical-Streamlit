import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Naive Bayes Classifier",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Naive Bayes Classifier")

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

# Replace ?? with NaN
df.replace("??", pd.NA, inplace=True)

# Convert columns
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

numeric_cols = list(df.select_dtypes(include="number").columns)

# Fill Missing Values
df[numeric_cols] = df[numeric_cols].fillna(
    df[numeric_cols].mean()
)

# -------------------------------------------------
# Create Target
# -------------------------------------------------

median_price = df["Price"].median()

df["Price_Category"] = df["Price"].apply(
    lambda x: "High" if x >= median_price else "Low"
)

st.subheader("Dataset Preview")

st.dataframe(df.head())

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

st.sidebar.header("Model Settings")

preferred = ["Age", "KM", "HP"]

default_features = [
    col for col in preferred
    if col in numeric_cols
]

if len(default_features) == 0:
    default_features = numeric_cols[:3]

features = st.sidebar.multiselect(
    "Select Features",
    options=numeric_cols,
    default=default_features
)

if len(features) == 0:
    st.warning("Please select at least one feature.")
    st.stop()

# -------------------------------------------------
# Prepare Data
# -------------------------------------------------

X = df[features]
y = df["Price_Category"]

scaler = StandardScaler()

X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# -------------------------------------------------
# Train Model
# -------------------------------------------------

model = GaussianNB()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

# -------------------------------------------------
# Accuracy
# -------------------------------------------------

st.metric(
    "Accuracy",
    f"{accuracy*100:.2f}%"
)

# -------------------------------------------------
# Confusion Matrix
# -------------------------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    prediction
)

st.dataframe(
    pd.DataFrame(
        cm,
        index=["Actual High", "Actual Low"],
        columns=["Predicted High", "Predicted Low"]
    )
)

# -------------------------------------------------
# Classification Report
# -------------------------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    prediction,
    output_dict=True
)

st.dataframe(
    pd.DataFrame(report).transpose()
)

# -------------------------------------------------
# Prediction Comparison
# -------------------------------------------------

st.subheader("Prediction Comparison")

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": prediction
})

st.dataframe(comparison.head(20))

# -------------------------------------------------
# Manual Prediction
# -------------------------------------------------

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

    user_scaled = scaler.transform([user_input])

    result = model.predict(user_scaled)[0]

    st.success(f"Predicted Price Category : {result}")