import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ==========================================================
# Page Configuration
# ==========================================================
st.set_page_config(
    page_title="Titanic ML Assignment",
    page_icon="🚢",
    layout="wide"
)

# ==========================================================
# Custom CSS for Modern Dark & Glowing AI Theme
# ==========================================================
st.markdown("""
<style>
    /* Global Background - Dark Tech Gradient */
    .stApp {
        background: radial-gradient(circle at 50% 10%, #1a1c29 0%, #0d0f17 60%, #050608 100%);
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }

    /* Glassmorphism Cards */
    .css-card {
        background: rgba(23, 27, 40, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 20px;
    }

    .css-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.15);
    }

    .css-card-selected {
        background: rgba(99, 102, 241, 0.12);
        border: 2px solid #6366f1;
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.25);
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }

    /* Glowing Gradient Headers */
    .gradient-title {
        background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 50%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -0.5px;
    }

    .gradient-text-teal {
        background: linear-gradient(135deg, #5eead4 0%, #14b8a6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    .gradient-text-purple {
        background: linear-gradient(135deg, #c084fc 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    .gradient-text-gold {
        background: linear-gradient(135deg, #fde047 0%, #eab308 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 16px 20px;
        backdrop-filter: blur(8px);
        transition: all 0.3s ease;
    }

    div[data-testid="stMetric"]:hover {
        border-color: #6366f1;
        box-shadow: 0 0 15px rgba(99, 102, 241, 0.3);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0d14 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Custom Divider */
    hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
        margin: 2rem 0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Sidebar Navigation
# ==========================================================
st.sidebar.markdown("<h2 style='color: #818cf8;'>🚢 Titanic ML Assignment</h2>", unsafe_allow_html=True)

st.sidebar.subheader("Sections")
st.sidebar.markdown("""
- [📖 Dataset](#1-dataset-description)
- [🔍 Missing Values](#2-missing-value-analysis)
- [⚙️ Feature Engineering](#3-feature-engineering)
- [📊 Correlation](#4-correlation-matrix)
- [✂️ Train/Test Split](#5-train-test-split)
- [⚖️ StandardScaler](#6-standardscaler)
- [🤖 Six Models](#7-machine-learning-models)
- [🔎 Selected Details](#selected-model-details)
- [📈 Comparison](#model-comparison)
- [🏆 Best Model](#overall-best-model)
- [🔮 Prediction](#unseen-passenger-prediction)
- [🎓 Conclusion](#final-assignment-conclusion)
""")

st.sidebar.markdown("---")
st.sidebar.caption("LDRP Institute of Technology & Research\n\nMCA Department • ML Assignment")

# ==========================================================
# Title Section
# ==========================================================
st.markdown("<h1 class='gradient-title' style='font-size: 2.8rem; margin-bottom: 0px;'>🚢 Titanic Machine Learning Assignment</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #94a3b8; font-size: 1.1rem; margin-top: 10px;'>MCA Semester 3 Practical Assignment • Subject Code: MCA 34</p>", unsafe_allow_html=True)

st.divider()

# ==========================================================
# Caching Data Loading & Preprocessing
# ==========================================================
@st.cache_data
def load_raw_data():
    BASE_DIR = Path(__file__).resolve().parent.parent
    csv_path = BASE_DIR / "titanic_dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {csv_path}")
    return pd.read_csv(csv_path)

@st.cache_data
def get_split_and_preprocessed_data():
    df = load_raw_data()
    
    # Feature Engineering (creates new features on the copy)
    df_eng = df.copy()
    df_eng['FamilySize'] = df_eng['SibSp'] + df_eng['Parch'] + 1
    df_eng['IsAlone'] = df_eng['FamilySize'].apply(lambda x: 1 if x == 1 else 0)
    
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']
    X = df_eng[features].copy()
    y = df_eng['Survived']
    
    # Train-Test Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit imputations on training split to avoid data leakage
    age_median = X_train['Age'].median()
    embarked_mode = X_train['Embarked'].mode()[0]
    
    # Impute missing values
    X_train['Age'] = X_train['Age'].fillna(age_median)
    X_test['Age'] = X_test['Age'].fillna(age_median)
    X_train['Embarked'] = X_train['Embarked'].fillna(embarked_mode)
    X_test['Embarked'] = X_test['Embarked'].fillna(embarked_mode)
    
    # Map Sex to numeric (male = 0, female = 1)
    X_train['Sex'] = X_train['Sex'].map({'male': 0, 'female': 1})
    X_test['Sex'] = X_test['Sex'].map({'male': 0, 'female': 1})
    
    # OneHotEncoder for Embarked port
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    emb_train = ohe.fit_transform(X_train[['Embarked']])
    emb_test = ohe.transform(X_test[['Embarked']])
    
    emb_cols = [f"Embarked_{cat}" for cat in ohe.categories_[0]]
    emb_train_df = pd.DataFrame(emb_train, columns=emb_cols, index=X_train.index)
    emb_test_df = pd.DataFrame(emb_test, columns=emb_cols, index=X_test.index)
    
    # Combine engineered and OHE features
    X_train_final = pd.concat([X_train.drop(columns=['Embarked']), emb_train_df], axis=1)
    X_test_final = pd.concat([X_test.drop(columns=['Embarked']), emb_test_df], axis=1)
    
    # StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_final)
    X_test_scaled = scaler.transform(X_test_final)
    
    # Keep dataframes for return
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train_final.columns, index=X_train_final.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test_final.columns, index=X_test_final.index)
    
    return {
        "X_train": X_train_final,
        "X_test": X_test_final,
        "X_train_scaled": X_train_scaled_df,
        "X_test_scaled": X_test_scaled_df,
        "y_train": y_train,
        "y_test": y_test,
        "ohe": ohe,
        "scaler": scaler,
        "age_median": age_median,
        "embarked_mode": embarked_mode,
        "emb_cols": emb_cols,
        "feature_names": X_train_final.columns.tolist()
    }

# ==========================================================
# Caching Model Training
# ==========================================================
@st.cache_resource
def train_all_models(X_train_scaled, y_train, X_test_scaled, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel="rbf", probability=True)
    }
    
    trained_models = {}
    metrics = {}
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        cm = confusion_matrix(y_test, y_pred)
        rep = classification_report(y_test, y_pred, output_dict=True)
        rep_txt = classification_report(y_test, y_pred)
        
        trained_models[name] = model
        metrics[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "Confusion Matrix": cm,
            "Classification Report": rep,
            "Classification Report Text": rep_txt
        }
        
    return trained_models, metrics

# ==========================================================
# Load and Preprocess Data
# ==========================================================
try:
    df_raw = load_raw_data()
    data = get_split_and_preprocessed_data()
    trained_models, metrics = train_all_models(
        data["X_train_scaled"], data["y_train"],
        data["X_test_scaled"], data["y_test"]
    )
except Exception as e:
    st.error(f"❌ Error loading/preprocessing Titanic dataset: {e}")
    st.info("Ensure the `titanic_dataset.csv` exists in the project root directory.")
    st.stop()

# Set default selection in session state
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "Logistic Regression"

# ==========================================================
# 📖 SECTION 1 — DATASET DESCRIPTION
# ==========================================================
st.markdown("<h2 id='1-dataset-description' class='gradient-text-teal'>📖 1. Dataset Description</h2>", unsafe_allow_html=True)
st.write("The Titanic dataset lists details of the passengers on board the Titanic and registers whether they survived or not. It is a classic dataset for binary classification machine learning pipelines.")

col_meta1, col_meta2 = st.columns(2)
with col_meta1:
    st.metric("Total Passengers (Rows)", f"{len(df_raw)}")
with col_meta2:
    st.metric("Features (Columns)", f"{len(df_raw.columns)}")

st.markdown("### First 5 Rows")
st.dataframe(df_raw.head())

st.markdown("### Last 5 Rows")
st.dataframe(df_raw.tail())

st.markdown("### Summary Statistics (`describe()`)")
st.dataframe(df_raw.describe(include='all'))

st.markdown("### Column Schema & Data Types")
schema_df = pd.DataFrame({
    "Column Name": df_raw.columns,
    "Data Type": df_raw.dtypes.astype(str)
}).reset_index(drop=True)
st.dataframe(schema_df, use_container_width=True)

st.markdown("### Column Description Table")
desc_markdown = """
| Column Name | Description | Values / Encoding |
| :--- | :--- | :--- |
| **PassengerId** | Unique passenger identifier | Integer |
| **Survived** | Target variable indicating survival | 0 = Did not survive, 1 = Survived |
| **Pclass** | Ticket class indicating socioeconomic status | 1 = First Class, 2 = Second Class, 3 = Third Class |
| **Name** | Passenger name | String |
| **Sex** | Passenger gender | 'male' or 'female' |
| **Age** | Passenger age in years | Float (has missing values) |
| **SibSp** | Number of siblings or spouses traveling with passenger | Integer |
| **Parch** | Number of parents or children traveling with passenger | Integer |
| **Ticket** | Ticket code | Alphanumeric |
| **Fare** | Ticket price paid | Float |
| **Cabin** | Cabin identifier | Alphanumeric (mostly missing) |
| **Embarked** | Port of embarkation | C = Cherbourg, Q = Queenstown, S = Southampton |
"""
st.markdown(desc_markdown)

st.divider()

# ==========================================================
# 🔍 SECTION 2 — MISSING VALUES
# ==========================================================
st.markdown("<h2 id='2-missing-value-analysis' class='gradient-text-purple'>🔍 2. Missing Value Analysis</h2>", unsafe_allow_html=True)

missing_cnt = df_raw.isnull().sum()
missing_pct = (missing_cnt / len(df_raw)) * 100
missing_summary = pd.DataFrame({
    "Missing Values": missing_cnt,
    "Missing Percentage": missing_pct.map("{:.2f}%".format)
})
st.dataframe(missing_summary, use_container_width=True)

st.markdown("### Missing Value Visualization")
fig_missing, ax_missing = plt.subplots(figsize=(8, 4))
sns.barplot(x=missing_cnt.index, y=missing_cnt.values, palette="flare", ax=ax_missing)
ax_missing.set_ylabel("Missing Count")
ax_missing.set_title("Missing Values Count per Feature")
plt.xticks(rotation=45, ha='right')

# Style plot for dark theme
fig_missing.patch.set_alpha(0.0)
ax_missing.patch.set_alpha(0.0)
fig_missing.patch.set_facecolor('none')
ax_missing.patch.set_facecolor('none')
ax_missing.title.set_color("#e2e8f0")
ax_missing.xaxis.label.set_color("#e2e8f0")
ax_missing.yaxis.label.set_color("#e2e8f0")
ax_missing.tick_params(colors="#94a3b8")
for spine in ax_missing.spines.values():
    spine.set_color((1.0, 1.0, 1.0, 0.1))

st.pyplot(fig_missing)

st.markdown("""
<div class="css-card">
    <h4 style="color: #c084fc; margin-top:0;">🔍 Observations and Imputation Guidelines</h4>
    <ul>
        <li><b>Age</b>: Missing 177 values (~19.87%). Imputed using the <b>median age</b> of training data to prevent outliers from skewing the results.</li>
        <li><b>Cabin</b>: Missing 687 values (~77.10%). Extremely sparse, so we will <b>drop</b> this column.</li>
        <li><b>Embarked</b>: Missing 2 values (~0.22%). Imputed using the <b>mode port</b> (Southampton / 'S') of the training split.</li>
        <li><b>Strategy</b>: Do NOT blindly delete rows containing missing values; otherwise, we would throw away ~77% of the dataset due to Cabin missing values. Imputing prevents data loss.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

st.divider()

# ==========================================================
# ⚙️ SECTION 3 — FEATURE ENGINEERING
# ==========================================================
st.markdown("<h2 id='3-feature-engineering' class='gradient-text-teal'>⚙️ 3. Feature Engineering</h2>", unsafe_allow_html=True)

st.markdown("""
To improve model predictive power and handle categorical data, the following steps were taken:
1. **Dropped Identifiers**: We dropped `PassengerId`, `Name`, `Ticket`, and `Cabin` because they contain highly specific unique text values that lead to overfitting or are mostly missing.
2. **Mapped Sex**: Gender mapped to integer: `male = 0`, `female = 1`.
3. **One-Hot Encoded Embarked**: Categorical port codes encoded using `OneHotEncoder(handle_unknown="ignore")`.
4. **Calculated FamilySize**: Combined features: `FamilySize = SibSp + Parch + 1` (including passenger).
5. **Calculated IsAlone**: Binary flag: `IsAlone = 1` if `FamilySize == 1` else `0`.
""")

st.markdown("### Preprocessed Training Features Preview")
st.dataframe(data["X_train"].head())

st.divider()

# ==========================================================
# 📊 SECTION 4 — CORRELATION MATRIX
# ==========================================================
st.markdown("<h2 id='4-correlation-matrix' class='gradient-text-purple'>📊 4. Correlation Matrix</h2>", unsafe_allow_html=True)
st.write("Pearson correlation matrix calculated on the engineered features:")

corr_matrix = data["X_train"].corr()
st.dataframe(corr_matrix, use_container_width=True)

st.markdown("### Correlation Heatmap")
fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_corr)
ax_corr.set_title("Feature Correlation Matrix")

# Style plot for dark theme
fig_corr.patch.set_alpha(0.0)
ax_corr.patch.set_alpha(0.0)
ax_corr.title.set_color("#e2e8f0")
ax_corr.tick_params(colors="#94a3b8")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

st.pyplot(fig_corr)

st.markdown("""
<div class="css-card">
    <h4 style="color: #a855f7; margin-top:0;">📊 Heatmap Observations</h4>
    <ul>
        <li><b>Sex (female = 1)</b> has a strong positive correlation with survival, suggesting females had a much higher survival rate.</li>
        <li><b>Pclass</b> has a negative correlation with survival, meaning lower class passengers (higher class number like 3) were less likely to survive.</li>
        <li><b>Fare</b> is positively correlated with survival, matching the Pclass socioeconomic trend.</li>
        <li><b>FamilySize</b> is correlated with SibSp and Parch, which is expected since it was constructed from them.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

st.divider()

# ==========================================================
# ✂️ SECTION 5 — TRAIN TEST SPLIT
# ==========================================================
st.markdown("<h2 id='5-train-test-split' class='gradient-text-teal'>✂️ 5. Train Test Split</h2>", unsafe_allow_html=True)

st.write("We separated our dataset into training and testing portions using scikit-learn's `train_test_split`:")
st.code("""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
""", language="python")

c_split1, c_split2, c_split3 = st.columns(3)
c_split1.metric("Training Samples (80%)", f"{len(data['y_train'])}")
c_split2.metric("Testing Samples (20%)", f"{len(data['y_test'])}")
c_split3.metric("Stratify On Target", "Survived")

st.divider()

# ==========================================================
# ⚖️ SECTION 6 — STANDARD SCALER
# ==========================================================
st.markdown("<h2 id='6-standardscaler' class='gradient-text-purple'>⚖️ 6. StandardScaler</h2>", unsafe_allow_html=True)

st.markdown("""
### Feature Standardization

`StandardScaler` standardizes features so that they have approximately mean 0 and standard deviation 1.
This is vital for distance-based algorithms like **KNN** and gradient descent algorithms like **Logistic Regression** and **SVM**.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

> [!IMPORTANT]
> **No Data Leakage**: We fit the scaler **ONLY** on the training split, and use it to transform both the training and testing sets. If we fitted on the entire dataset, metrics like mean and standard deviation would include testing details, leading to data leakage.
""")

st.markdown("### Preprocessed & Scaled Features Preview")
st.dataframe(data["X_train_scaled"].head())

st.divider()

# ==========================================================
# 🤖 SECTION 7 — SIX MODELS
# ==========================================================
st.markdown("<h2 id='7-machine-learning-models' class='gradient-text-teal'>🤖 7. Machine Learning Models</h2>", unsafe_allow_html=True)
st.write("Six machine learning models have been trained and evaluated. Select any card below to view its detailed metrics, confusion matrix, and classification report.")

# Grid of 2x3 for model cards
c_card1, c_card2, c_card3 = st.columns(3)
c_card4, c_card5, c_card6 = st.columns(3)

card_configs = [
    {"name": "Logistic Regression", "icon": "📊", "desc": "Linear boundary classification model", "col": c_card1},
    {"name": "Naive Bayes", "icon": "🧠", "desc": "Probabilistic Gaussian distribution model", "col": c_card2},
    {"name": "KNN", "icon": "👥", "desc": "Distance-based nearest neighbor classification", "col": c_card3},
    {"name": "Decision Tree", "icon": "🌳", "desc": "Hierarchical splitting classification tree", "col": c_card4},
    {"name": "Random Forest", "icon": "🌲", "desc": "Ensemble of multiple independent decision trees", "col": c_card5},
    {"name": "SVM", "icon": "🎯", "desc": "Support Vector Machine classifier with RBF kernel", "col": c_card6}
]

for conf in card_configs:
    name = conf["name"]
    icon = conf["icon"]
    desc = conf["desc"]
    col = conf["col"]
    acc = metrics[name]["Accuracy"] * 100
    
    with col:
        is_selected = st.session_state.selected_model == name
        card_class = "css-card-selected" if is_selected else "css-card"
        
        st.markdown(f"""
        <div class="{card_class}">
            <div style="font-size: 1.4rem; font-weight: 700; margin-bottom: 5px;">{icon} {name}</div>
            <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 12px; height: 38px; overflow: hidden;">{desc}</div>
            <div style="font-size: 1.2rem; font-weight: 700; color: #6366f1;">Accuracy: {acc:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("View Model", key=f"btn_{name.replace(' ', '_').lower()}", use_container_width=True):
            st.session_state.selected_model = name
            st.rerun()

st.divider()

# ==========================================================
# 🔎 SELECTED MODEL DETAILS
# ==========================================================
sel_name = st.session_state.selected_model
sel_metrics = metrics[sel_name]

# Define Icons
sel_icon = "📊"
if sel_name == "Naive Bayes": sel_icon = "🧠"
elif sel_name == "KNN": sel_icon = "👥"
elif sel_name == "Decision Tree": sel_icon = "🌳"
elif sel_name == "Random Forest": sel_icon = "🌲"
elif sel_name == "SVM": sel_icon = "🎯"

st.markdown(f"<h2 id='selected-model-details' class='gradient-text-purple'>🔎 {sel_icon} {sel_name} Results</h2>", unsafe_allow_html=True)

# Grid metrics
c_met1, c_met2, c_met3, c_met4 = st.columns(4)
c_met1.metric("Accuracy", f"{sel_metrics['Accuracy']*100:.2f}%")
c_met2.metric("Precision", f"{sel_metrics['Precision']*100:.2f}%")
c_met3.metric("Recall", f"{sel_metrics['Recall']*100:.2f}%")
c_met4.metric("F1 Score", f"{sel_metrics['F1 Score']*100:.2f}%")

col_det1, col_det2, col_det3 = st.columns(3)

with col_det1:
    st.markdown("### 📊 Metrics Graph")
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Value": [
            sel_metrics["Accuracy"] * 100,
            sel_metrics["Precision"] * 100,
            sel_metrics["Recall"] * 100,
            sel_metrics["F1 Score"] * 100
        ]
    })
    fig_metrics, ax_metrics = plt.subplots(figsize=(5, 4.5))
    sns.barplot(x="Metric", y="Value", data=metrics_df, palette="viridis", ax=ax_metrics)
    ax_metrics.set_ylim(0, 105)
    ax_metrics.set_title(f"Metrics (%) - {sel_name}", fontsize=11)
    ax_metrics.set_ylabel("Percentage (%)")
    for index, row in metrics_df.iterrows():
        ax_metrics.text(index, row['Value'] + 1, f"{row['Value']:.1f}%", ha='center', color='#cbd5e1', fontweight='bold', fontsize=9)
    fig_metrics.patch.set_alpha(0.0)
    ax_metrics.patch.set_alpha(0.0)
    fig_metrics.patch.set_facecolor('none')
    ax_metrics.patch.set_facecolor('none')
    ax_metrics.title.set_color("#e2e8f0")
    ax_metrics.xaxis.label.set_color("#e2e8f0")
    ax_metrics.yaxis.label.set_color("#e2e8f0")
    ax_metrics.tick_params(colors="#94a3b8")
    for spine in ax_metrics.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.1))
    st.pyplot(fig_metrics)

with col_det2:
    st.markdown("### 🔥 Confusion Matrix")
    cm = sel_metrics["Confusion Matrix"]
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Dead", "Survived"],
        yticklabels=["Dead", "Survived"],
        ax=ax_cm, cbar=False
    )
    ax_cm.set_title(f"Confusion Matrix ({sel_name})", fontsize=11)
    fig_cm.patch.set_alpha(0.0)
    ax_cm.patch.set_alpha(0.0)
    fig_cm.patch.set_facecolor('none')
    ax_cm.patch.set_facecolor('none')
    ax_cm.title.set_color("#e2e8f0")
    ax_cm.tick_params(colors="#94a3b8")
    for text in ax_cm.texts:
        text.set_fontsize(11)
        val = int(text.get_text())
        if val > (cm.max() / 2):
            text.set_color("white")
        else:
            text.set_color("#0f172a")
    st.pyplot(fig_cm)

with col_det3:
    st.markdown("### 📈 Actual vs Predicted Counts")
    model_obj = trained_models[sel_name]
    y_pred_sel = model_obj.predict(data["X_test_scaled"])
    
    actual_0 = (data["y_test"] == 0).sum()
    actual_1 = (data["y_test"] == 1).sum()
    pred_0 = (y_pred_sel == 0).sum()
    pred_1 = (y_pred_sel == 1).sum()
    
    counts_df = pd.DataFrame({
        "Category": ["Act Dead", "Act Surv", "Pred Dead", "Pred Surv"],
        "Count": [actual_0, actual_1, pred_0, pred_1],
        "Type": ["Actual", "Actual", "Predicted", "Predicted"]
    })
    
    fig_act_pred, ax_act_pred = plt.subplots(figsize=(5, 4.5))
    sns.barplot(x="Category", y="Count", data=counts_df, hue="Type", palette="muted", ax=ax_act_pred, legend=False)
    ax_act_pred.set_title("Actual vs Predicted Counts", fontsize=11)
    fig_act_pred.patch.set_alpha(0.0)
    ax_act_pred.patch.set_alpha(0.0)
    fig_act_pred.patch.set_facecolor('none')
    ax_act_pred.patch.set_facecolor('none')
    ax_act_pred.title.set_color("#e2e8f0")
    ax_act_pred.xaxis.label.set_color("#e2e8f0")
    ax_act_pred.yaxis.label.set_color("#e2e8f0")
    ax_act_pred.tick_params(colors="#94a3b8")
    for spine in ax_act_pred.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.1))
    st.pyplot(fig_act_pred)

st.markdown("### 📋 Classification Report Details")
col_rep1, col_rep2 = st.columns(2)
with col_rep1:
    st.code(sel_metrics["Classification Report Text"])
with col_rep2:
    # Dataframe formatted report
    rep_df = pd.DataFrame(sel_metrics["Classification Report"]).transpose()
    st.dataframe(rep_df, use_container_width=True)

st.markdown("""
<div class="css-card">
    <h4 style="color: #6366f1; margin-top:0;">📋 Metrics Explanation</h4>
    <ul>
        <li><b>Precision</b>: Out of all passengers predicted by the model as survivors, how many actually survived. It measures prediction reliability (avoids False Positives).</li>
        <li><b>Recall</b>: Out of all actual survivors, how many did the model correctly identify. It measures sensitivity (avoids False Negatives).</li>
        <li><b>F1 Score</b>: The harmonic mean of precision and recall, serving as a balanced metric especially when class distributions vary.</li>
        <li><b>Support</b>: The actual number of observations in each class inside the test subset.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

st.divider()

# ==========================================================
# 📈 MODEL COMPARISON
# ==========================================================
st.markdown("<h2 id='model-comparison' class='gradient-text-teal'>📈 Model Comparison</h2>", unsafe_allow_html=True)
st.write("Detailed comparison of test set metrics across all six trained classifiers, sorted by Accuracy descending:")

rows_comp = []
for name, m_info in metrics.items():
    rows_comp.append({
        "Model": name,
        "Accuracy": round(m_info["Accuracy"] * 100, 2),
        "Precision": round(m_info["Precision"] * 100, 2),
        "Recall": round(m_info["Recall"] * 100, 2),
        "F1 Score": round(m_info["F1 Score"] * 100, 2)
    })
    
df_comp = pd.DataFrame(rows_comp).sort_values("Accuracy", ascending=False).reset_index(drop=True)
st.dataframe(df_comp, use_container_width=True)

# Comparison Charts
col_ch1, col_ch2 = st.columns(2)

with col_ch1:
    st.markdown("### Test Accuracy Comparison")
    fig_bar, ax_bar = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x="Accuracy", y="Model", data=df_comp, palette="viridis", ax=ax_bar)
    ax_bar.set_xlim(0, 100)
    for index, row in df_comp.iterrows():
        ax_bar.text(row['Accuracy'] + 1, index, f"{row['Accuracy']:.2f}%", va='center', color='#cbd5e1', fontweight='bold')
    
    # Theme configuration
    fig_bar.patch.set_alpha(0.0)
    ax_bar.patch.set_alpha(0.0)
    fig_bar.patch.set_facecolor('none')
    ax_bar.patch.set_facecolor('none')
    ax_bar.title.set_color("#e2e8f0")
    ax_bar.xaxis.label.set_color("#e2e8f0")
    ax_bar.yaxis.label.set_color("#e2e8f0")
    ax_bar.tick_params(colors="#94a3b8")
    for spine in ax_bar.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.1))
        
    st.pyplot(fig_bar)

with col_ch2:
    st.markdown("### Precision, Recall, and F1 Score Comparison")
    melted_comp = df_comp.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1 Score"], var_name="Metric", value_name="Percentage")
    fig_group, ax_group = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x="Model", y="Percentage", hue="Metric", data=melted_comp, palette="muted", ax=ax_group)
    ax_group.set_ylim(0, 105)
    plt.xticks(rotation=20, ha='right')
    ax_group.legend(facecolor=(15/255, 23/255, 42/255, 0.85), edgecolor=(1.0, 1.0, 1.0, 0.1), labelcolor='white')
    
    # Theme configuration
    fig_group.patch.set_alpha(0.0)
    ax_group.patch.set_alpha(0.0)
    fig_group.patch.set_facecolor('none')
    ax_group.patch.set_facecolor('none')
    ax_group.title.set_color("#e2e8f0")
    ax_group.xaxis.label.set_color("#e2e8f0")
    ax_group.yaxis.label.set_color("#e2e8f0")
    ax_group.tick_params(colors="#94a3b8")
    for spine in ax_group.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.1))
        
    st.pyplot(fig_group)

st.divider()

# ==========================================================
# 🏆 OVERALL BEST MODEL
# ==========================================================
st.markdown("<h2 id='overall-best-model' class='gradient-text-gold'>🏆 Overall Best Model</h2>", unsafe_allow_html=True)

# Find the best model based on Accuracy
best_model_name = df_comp.loc[df_comp["Accuracy"].idxmax()]["Model"]
best_metrics = metrics[best_model_name]

st.markdown(f"""
<div class="css-card" style="border: 2px solid #eab308; background: rgba(234, 179, 8, 0.06);">
    <div style="font-size: 1.8rem; font-weight: 800; color: #fde047; margin-bottom: 8px;">🏆 Best Performing Model: {best_model_name}</div>
    <p style="color: #e2e8f0; font-size: 1.1rem; margin-top: 5px;">Based on evaluated test accuracy, the top performing classifier is <b>{best_model_name}</b>.</p>
    <div style="display: flex; gap: 40px; margin-top: 15px;">
        <div><b>Accuracy:</b> <span style="color:#fde047; font-weight:bold; font-size:1.15rem;">{best_metrics['Accuracy']*100:.2f}%</span></div>
        <div><b>Precision:</b> <span style="color:#e2e8f0; font-weight:bold; font-size:1.1rem;">{best_metrics['Precision']*100:.2f}%</span></div>
        <div><b>Recall:</b> <span style="color:#e2e8f0; font-weight:bold; font-size:1.1rem;">{best_metrics['Recall']*100:.2f}%</span></div>
        <div><b>F1 Score:</b> <span style="color:#e2e8f0; font-weight:bold; font-size:1.1rem;">{best_metrics['F1 Score']*100:.2f}%</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ==========================================================
# 🔮 BEST MODEL PREDICTION & UNSEEN PASSENGER PREDICTION
# ==========================================================
st.markdown("<h2 id='unseen-passenger-prediction' class='gradient-text-teal'>🔮 Unseen Passenger Prediction</h2>", unsafe_allow_html=True)
st.write("Predict the survival status of an unseen passenger using the trained classifiers. The form defaults are pre-filled with the academic assignment parameters:")

# Unseen passenger inputs
with st.form("prediction_form"):
    col_pred1, col_pred2, col_pred3 = st.columns(3)
    p_class = col_pred1.selectbox("Pclass (Passenger Class)", [1, 2, 3], index=1, help="1 = First Class, 2 = Second Class, 3 = Third Class")
    p_sex = col_pred2.selectbox("Sex", ["male", "female"], index=0, help="Passenger gender")
    p_age = col_pred3.number_input("Age", min_value=0.1, max_value=100.0, value=35.0, step=1.0)
    
    col_pred4, col_pred5, col_pred6 = st.columns(3)
    p_sibsp = col_pred4.number_input("SibSp (Siblings/Spouses travelling with)", min_value=0, max_value=10, value=2)
    p_parch = col_pred5.number_input("Parch (Parents/Children travelling with)", min_value=0, max_value=10, value=0)
    p_fare = col_pred6.number_input("Fare (Ticket Price paid)", min_value=0.0, max_value=600.0, value=16.7)
    
    p_embarked = st.selectbox("Embarked Port", ["S", "C", "Q"], index=0, help="S = Southampton, C = Cherbourg, Q = Queenstown")
    
    st.markdown("### Choose Prediction Engine:")
    pred_engine_choice = st.radio(
        "Model Selection for Inference:",
        [
            f"🔮 Predict using Selected Model ({sel_name})",
            f"🏆 Predict using Best Model ({best_model_name})"
        ]
    )
    
    submit_pred = st.form_submit_button("🔮 Predict Survival")

if submit_pred:
    # 1. Feature Engineering on unseen data
    fam_size = p_sibsp + p_parch + 1
    is_alone = 1 if fam_size == 1 else 0
    
    # Encoded parameters
    sex_num = 0 if p_sex == 'male' else 1
    
    # Map raw parameters to preprocessed representation
    new_passenger = pd.DataFrame([{
        'Pclass': p_class,
        'Sex': sex_num,
        'Age': p_age,
        'SibSp': p_sibsp,
        'Parch': p_parch,
        'Fare': p_fare,
        'FamilySize': fam_size,
        'IsAlone': is_alone,
        'Embarked': p_embarked
    }])
    
    # 2. OHE Embarked
    emb_ohe_out = data["ohe"].transform(new_passenger[['Embarked']])
    emb_ohe_df = pd.DataFrame(emb_ohe_out, columns=data["emb_cols"], index=new_passenger.index)
    new_passenger_proc = pd.concat([new_passenger.drop(columns=['Embarked']), emb_ohe_df], axis=1)
    
    # Ensure matching column structure
    new_passenger_proc = new_passenger_proc[data["feature_names"]]
    
    # 3. StandardScaler transform
    new_passenger_scaled = data["scaler"].transform(new_passenger_proc)
    
    # Determine model choice
    active_model_name = sel_name if "Selected Model" in pred_engine_choice else best_model_name
    active_model = trained_models[active_model_name]
    
    # Prediction
    pred_val = active_model.predict(new_passenger_scaled)[0]
    
    st.markdown(f"### Prediction Details ({active_model_name})")
    
    if pred_val == 1:
        st.success("### 🟢 SURVIVED")
        st.markdown(f"The selected **{active_model_name}** model predicts that this passenger survived.")
    else:
        st.error("### 🔴 DID NOT SURVIVE")
        st.markdown(f"The selected **{active_model_name}** model predicts that this passenger did not survive.")
        
    # Probability output (if model has predict_proba)
    if hasattr(active_model, "predict_proba"):
        probs = active_model.predict_proba(new_passenger_scaled)[0]
        c_prob1, c_prob2 = st.columns(2)
        c_prob1.metric("Survival Probability", f"{probs[1]*100:.2f}%")
        c_prob2.metric("Did Not Survive Probability", f"{probs[0]*100:.2f}%")
    else:
        st.write("Probability is not available for this model.")

st.divider()

# ==========================================================
# 📥 DOWNLOAD RESULTS
# ==========================================================
st.markdown("## 📥 Download Practical Results")
st.write("Download model comparisons or the complete engineered dataset as CSV files:")

c_down1, c_down2 = st.columns(2)

with c_down1:
    comp_csv = df_comp.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Model Comparison (titanic_model_comparison.csv)",
        data=comp_csv,
        file_name="titanic_model_comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

with c_down2:
    # Build complete engineered dataset
    X_train_full = data["X_train"].copy()
    X_train_full['Survived'] = data["y_train"]
    X_test_full = data["X_test"].copy()
    X_test_full['Survived'] = data["y_test"]
    engineered_df = pd.concat([X_train_full, X_test_full]).sort_index()
    
    eng_csv = engineered_df.to_csv(index=True).encode('utf-8')
    st.download_button(
        label="📥 Download Engineered Dataset (titanic_engineered_dataset.csv)",
        data=eng_csv,
        file_name="titanic_engineered_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

# ==========================================================
# 🎓 FINAL ASSIGNMENT CONCLUSION
# ==========================================================
st.markdown("<h2 id='final-assignment-conclusion' class='gradient-text-gold'>🎓 Final Assignment Conclusion</h2>", unsafe_allow_html=True)

# Generate a dynamic conclusion based on actual best model
unseen_default = pd.DataFrame([{
    'Pclass': 2,
    'Sex': 0, # male
    'Age': 35.0,
    'SibSp': 2,
    'Parch': 0,
    'Fare': 16.7,
    'FamilySize': 3,
    'IsAlone': 0,
    'Embarked': 'S'
}])
emb_unseen_def = data["ohe"].transform(unseen_default[['Embarked']])
emb_unseen_def_df = pd.DataFrame(emb_unseen_def, columns=data["emb_cols"], index=unseen_default.index)
unseen_def_processed = pd.concat([unseen_default.drop(columns=['Embarked']), emb_unseen_def_df], axis=1)
unseen_def_processed = unseen_def_processed[data["feature_names"]]
unseen_def_scaled = data["scaler"].transform(unseen_def_processed)

best_model_obj = trained_models[best_model_name]
best_pred_val = best_model_obj.predict(unseen_def_scaled)[0]
best_pred_str = "Survived 🟢" if best_pred_val == 1 else "Did Not Survive 🔴"

conclusion_markdown = f"""
Six machine learning classifiers were trained and tested on the Titanic dataset:
**Logistic Regression**, **Naive Bayes**, **KNN**, **Decision Tree**, **Random Forest**, and **SVM**.

The models were evaluated using **Accuracy**, **Precision**, **Recall**, and **F1 Score**.

Based on the test accuracy, the best-performing model was **{best_model_name}** with
an accuracy of **{best_metrics['Accuracy']*100:.2f}%**.

The selected model was then used to predict the survival of unseen passenger data (Rev. Juozas Montvilla: Pclass=2, Sex=male, Age=35, SibSp=2, Parch=0, Fare=16.7, Embarked=S).

The prediction was **{best_pred_str}**.
"""

st.markdown(f"""
<div class="css-card" style="background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(99, 102, 241, 0.2);">
    {conclusion_markdown}
</div>
""", unsafe_allow_html=True)
