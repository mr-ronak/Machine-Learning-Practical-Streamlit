import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LinearRegression

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="Linear Regression - House Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Linear Regression with One Variable")

st.markdown("""
### House Price Prediction using Linear Regression

This practical predicts the **house price** based on the **area (square feet)** using
the Linear Regression algorithm.
""")

# -------------------------------------------------------
# Load Dataset
# -------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

csv_file = BASE_DIR / "homeprices.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

# -------------------------------------------------------
# Dataset Preview
# -------------------------------------------------------

st.subheader("📄 Dataset")

st.dataframe(df)

# -------------------------------------------------------
# Dataset Information
# -------------------------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Features", "1")

# -------------------------------------------------------
# Scatter Plot
# -------------------------------------------------------

st.subheader("📊 Scatter Plot")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(
    df["area"],
    df["price"],
    color="red",
    marker="*",
    s=150
)

ax.set_xlabel("Area (Square Feet)")
ax.set_ylabel("House Price")
ax.set_title("Area vs Price")

st.pyplot(fig)

# -------------------------------------------------------
# Prepare Data
# -------------------------------------------------------

X = df[["area"]]

y = df["price"]

# -------------------------------------------------------
# Train Model
# -------------------------------------------------------

model = LinearRegression()

model.fit(X, y)

# -------------------------------------------------------
# Model Parameters
# -------------------------------------------------------

st.subheader("📌 Model Parameters")

c1, c2 = st.columns(2)

c1.metric(
    "Slope (Coefficient)",
    round(model.coef_[0],2)
)

c2.metric(
    "Intercept",
    round(model.intercept_,2)
)

# -------------------------------------------------------
# Regression Line
# -------------------------------------------------------

st.subheader("📈 Best Fit Line")

fig2, ax2 = plt.subplots(figsize=(8,5))

ax2.scatter(
    df.area,
    df.price,
    color="red",
    marker="*",
    s=150,
    label="Actual Data"
)

ax2.plot(
    df.area,
    model.predict(X),
    color="blue",
    linewidth=2,
    label="Regression Line"
)

ax2.set_xlabel("Area")
ax2.set_ylabel("Price")
ax2.legend()

st.pyplot(fig2)

# -------------------------------------------------------
# Manual Prediction
# -------------------------------------------------------

st.subheader("🏠 Predict House Price")

area = st.number_input(
    "Enter Area (Square Feet)",
    min_value=500,
    value=3300,
    step=100
)

if st.button("Predict Price"):

    prediction = model.predict([[area]])

    st.success(
        f"Predicted House Price = ${prediction[0]:,.2f}"
    )

# -------------------------------------------------------
# Sample Predictions
# -------------------------------------------------------

st.subheader("🧮 Example Predictions")

col1, col2 = st.columns(2)

with col1:

    if st.button("Predict for 3300 sq.ft"):

        result = model.predict([[3300]])

        st.info(f"Price = ${result[0]:,.2f}")

with col2:

    if st.button("Predict for 5000 sq.ft"):

        result = model.predict([[5000]])

        st.info(f"Price = ${result[0]:,.2f}")

# -------------------------------------------------------
# Formula
# -------------------------------------------------------

st.subheader("📐 Linear Regression Equation")

st.latex(r"Price = m \times Area + b")

st.write("Where:")

st.write(f"**m (Slope)** = {model.coef_[0]:.4f}")

st.write(f"**b (Intercept)** = {model.intercept_:.4f}")

st.write(f"**Equation:**")

st.code(
    f"Price = ({model.coef_[0]:.4f}) × Area + ({model.intercept_:.4f})"
)

# -------------------------------------------------------
# Conclusion
# -------------------------------------------------------

st.subheader("✅ Conclusion")

st.write("""
The Linear Regression model learns the relationship between
house area and price. Using the equation of the regression line,
it can predict the selling price of a new house based on its area.
""")