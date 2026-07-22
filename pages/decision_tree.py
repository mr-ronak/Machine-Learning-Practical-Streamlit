import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Decision Tree",
    page_icon="🌳"
)

st.title("🌳 Decision Tree Classification")

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

st.success("Dataset Loaded Successfully!")

# -------------------------------------------------
# Dataset Preview
# -------------------------------------------------

st.subheader("Dataset")

st.dataframe(df.head())

# -------------------------------------------------
# Create Target Column
# -------------------------------------------------

median_price = df["Price"].median()

df["Price_Category"] = df["Price"].apply(
    lambda x: "High" if x >= median_price else "Low"
)

st.subheader("Target Column")

st.write("Price_Category created automatically.")

# -------------------------------------------------
# Feature Selection
# -------------------------------------------------

features = ["Age", "KM", "HP"]

X = df[features]

y = df["Price_Category"]

# -------------------------------------------------
# Train Test Split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------------------------
# Train Model
# -------------------------------------------------

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

# -------------------------------------------------
# Accuracy
# -------------------------------------------------

st.subheader("Model Accuracy")

accuracy = accuracy_score(y_test, prediction)

st.metric("Accuracy", f"{accuracy*100:.2f}%")

# -------------------------------------------------
# Confusion Matrix
# -------------------------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, prediction)

st.write(cm)

# -------------------------------------------------
# Classification Report
# -------------------------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    prediction,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())

# -------------------------------------------------
# Tree Visualization
# -------------------------------------------------

st.subheader("Decision Tree")

fig, ax = plt.subplots(figsize=(15,8))

plot_tree(
    model,
    feature_names=features,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    ax=ax
)

st.pyplot(fig)

# -------------------------------------------------
# Manual Prediction
# -------------------------------------------------

st.subheader("Predict Category")

age = st.number_input("Age", value=10)

km = st.number_input("KM", value=50000)

hp = st.number_input("HP", value=90)

if st.button("Predict"):

    result = model.predict([[age, km, hp]])

    st.success(f"Predicted Category : {result[0]}")