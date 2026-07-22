import streamlit as st

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Machine Learning Practical Dashboard",
    page_icon="🤖",
    layout="wide"
)

# ==========================================================
# Header
# ==========================================================

st.title("🤖 Machine Learning Practical Dashboard")

st.markdown("""
Welcome to the **Machine Learning Practical Application** developed using
**Python**, **Streamlit**, **Pandas**, **NumPy**, **Matplotlib**,
**Scikit-Learn**, and **Seaborn**.

Use the **left sidebar** to navigate through the practicals.
""")

st.divider()

# ==========================================================
# Developer Information
# ==========================================================

st.header("👨‍💻 Developer Information")

col1, col2 = st.columns(2)

with col1:
    st.info("""
**Name:** Ronak Parmar

**Course:** Master of Computer Applications (MCA)

**Institute:** LDRP Institute of Technology & Research

**Project:** Machine Learning Practical Application
""")

with col2:
    st.success("""
### Project Features

✔ Interactive Dashboard

✔ Machine Learning Algorithms

✔ Data Analysis

✔ Data Visualization

✔ Classification Models

✔ Regression Models

✔ Clustering

✔ API Integration
""")

# ==========================================================
# Practical List
# ==========================================================

st.header("📚 Completed Practicals")

col1, col2 = st.columns(2)

with col1:

    st.success("Data Analysis")

    st.markdown("""
- 📝 Job Application Form
- 📊 Dataset Display
- 📈 Data Visualization
- 🧹 Data Cleaning
- 🔥 Correlation Matrix
- 🌐 Read API
""")

with col2:

    st.success("Machine Learning")

    st.markdown("""
- 📉 Linear Regression
- 🌳 Decision Tree
- 🎯 K-Means Clustering
- 📊 Logistic Regression
- 🌲 Random Forest
- 👥 KNN Classifier
- 🧠 Naive Bayes
- 🎯 Support Vector Machine
- 🏆 Model Comparison Dashboard
""")

st.divider()

# ==========================================================
# Technologies
# ==========================================================

st.header("🛠 Technologies Used")

c1, c2, c3 = st.columns(3)

with c1:

    st.subheader("Programming")

    st.markdown("""
- Python
- Streamlit
- Pandas
- NumPy
""")

with c2:

    st.subheader("Visualization")

    st.markdown("""
- Matplotlib
- Seaborn
""")

with c3:

    st.subheader("Machine Learning")

    st.markdown("""
- Scikit-Learn
- Classification
- Regression
- Clustering
""")

st.divider()

# ==========================================================
# Machine Learning Algorithms
# ==========================================================

st.header("🤖 Machine Learning Algorithms Included")

alg1, alg2, alg3 = st.columns(3)

with alg1:

    st.markdown("""
### Supervised Learning

- Linear Regression
- Logistic Regression
- Decision Tree
""")

with alg2:

    st.markdown("""
### Classification

- Random Forest
- KNN
- Naive Bayes
- SVM
""")

with alg3:

    st.markdown("""
### Unsupervised Learning

- K-Means Clustering
""")

st.divider()

# ==========================================================
# Project Statistics
# ==========================================================

st.header("📊 Project Statistics")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Pages", "15")
m2.metric("ML Algorithms", "8")
m3.metric("Dataset", "Toyota.csv")
m4.metric("Status", "Completed")

st.divider()

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.success("📂 Navigation")

st.sidebar.markdown("## Available Pages")

pages = [
    "🏠 Home",
    "📝 Job Application Form",
    "📊 Dataset Display",
    "📈 Data Visualization",
    "🧹 Data Cleaning",
    "🔥 Correlation Matrix",
    "🌐 Read API",
    "📉 Linear Regression",
    "🌳 Decision Tree",
    "🎯 K-Means Clustering",
    "📊 Logistic Regression",
    "🌲 Random Forest",
    "👥 KNN Classifier",
    "🧠 Naive Bayes",
    "🎯 SVM",
    "🏆 Model Comparison"
]

for page in pages:
    st.sidebar.write(page)

st.sidebar.markdown("---")
st.sidebar.info("Select any page from the sidebar to begin.")

# ==========================================================
# Footer
# ==========================================================

st.divider()

st.markdown(
    """
<div style="text-align:center">

### 🤖 Machine Learning Practical Dashboard

Developed by **Ronak Parmar**

Master of Computer Applications (MCA)

LDRP Institute of Technology & Research

Python • Streamlit • Scikit-Learn • Pandas • NumPy • Matplotlib

© 2026 All Rights Reserved.

</div>
""",
unsafe_allow_html=True
)