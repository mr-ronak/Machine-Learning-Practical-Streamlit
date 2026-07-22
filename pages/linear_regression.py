import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------

st.set_page_config(
    page_title="Linear Regression",
    page_icon="📈"
)

st.title("📈 Linear Regression")

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

st.subheader("Dataset Preview")

st.dataframe(df.head())

# ---------------------------------------------------
# Numeric Columns
# ---------------------------------------------------

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

# ---------------------------------------------------
# Select Features
# ---------------------------------------------------

st.sidebar.header("Model Settings")

target = st.sidebar.selectbox(
    "Select Target Column",
    numeric_columns
)

features = st.sidebar.multiselect(
    "Select Feature Columns",
    [col for col in numeric_columns if col != target],
    default=[col for col in numeric_columns if col != target][:2]
)

if len(features) == 0:

    st.warning("Please select at least one feature column.")

    st.stop()

# ---------------------------------------------------
# Prepare Data
# ---------------------------------------------------

X = df[features]

y = df[target]

# ---------------------------------------------------
# Train Test Split
# ---------------------------------------------------

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2,
    0.1
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

# ---------------------------------------------------
# Metrics
# ---------------------------------------------------

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    round(mean_absolute_error(y_test, prediction),2)
)

col2.metric(
    "MSE",
    round(mean_squared_error(y_test, prediction),2)
)

col3.metric(
    "R² Score",
    round(r2_score(y_test, prediction),4)
)

# ---------------------------------------------------
# Actual vs Predicted
# ---------------------------------------------------

result = pd.DataFrame({

    "Actual": y_test.values,
    "Predicted": prediction

})

st.subheader("Prediction Result")

st.dataframe(result.head(20))

# ---------------------------------------------------
# Scatter Plot
# ---------------------------------------------------

st.subheader("Actual vs Predicted")

fig, ax = plt.subplots(figsize=(7,5))

ax.scatter(
    y_test,
    prediction
)

ax.set_xlabel("Actual")

ax.set_ylabel("Predicted")

ax.set_title("Actual vs Predicted Values")

st.pyplot(fig)

# ---------------------------------------------------
# Regression Coefficients
# ---------------------------------------------------

st.subheader("Feature Importance")

coef = pd.DataFrame({

    "Feature": features,

    "Coefficient": model.coef_

})

st.dataframe(coef)

# ---------------------------------------------------
# Manual Prediction
# ---------------------------------------------------

st.subheader("Predict New Value")

user_input = []

for feature in features:

    value = st.number_input(
        feature,
        value=float(df[feature].mean())
    )

    user_input.append(value)

if st.button("Predict"):

    new_prediction = model.predict([user_input])

    st.success(f"Predicted {target} : {new_prediction[0]:.2f}")