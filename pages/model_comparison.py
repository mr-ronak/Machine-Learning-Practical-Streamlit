
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

st.set_page_config(page_title="Model Comparison", page_icon="🏆", layout="wide")
st.title("🏆 Machine Learning Model Comparison Dashboard")

BASE_DIR = Path(__file__).resolve().parent.parent
csv_file = BASE_DIR / "Toyota.csv"

df = pd.read_csv(csv_file)

df.replace("??", pd.NA, inplace=True)

for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="ignore")

numeric_cols = list(df.select_dtypes(include="number").columns)
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

if "Price" not in df.columns:
    st.error("Price column not found.")
    st.stop()

median_price = df["Price"].median()
df["Price_Category"] = df["Price"].apply(lambda x: "High" if x >= median_price else "Low")

preferred = ["Age","KM","HP"]
default = [c for c in preferred if c in numeric_cols]
if not default:
    default = numeric_cols[:min(3,len(numeric_cols))]

features = st.sidebar.multiselect("Features", numeric_cols, default=default)
if not features:
    st.stop()

X = df[features]
y = df["Price_Category"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.25,random_state=42,stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100,random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(kernel="rbf")
}

rows = []
cms = {}

for name,model in models.items():
    start = time.perf_counter()
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    elapsed = time.perf_counter()-start

    rows.append({
        "Model":name,
        "Accuracy":round(accuracy_score(y_test,pred)*100,2),
        "Precision":round(precision_score(y_test,pred,pos_label="High")*100,2),
        "Recall":round(recall_score(y_test,pred,pos_label="High")*100,2),
        "F1 Score":round(f1_score(y_test,pred,pos_label="High")*100,2),
        "Training Time (sec)":round(elapsed,4)
    })
    cms[name]=confusion_matrix(y_test,pred)

result = pd.DataFrame(rows).sort_values("Accuracy",ascending=False).reset_index(drop=True)

st.subheader("📋 Model Performance")
st.dataframe(result,use_container_width=True)

best = result.iloc[0]

c1,c2,c3 = st.columns(3)
c1.metric("🏆 Best Model",best["Model"])
c2.metric("Accuracy",f'{best["Accuracy"]:.2f}%')
c3.metric("Training Time",f'{best["Training Time (sec)"]:.4f}s')

st.subheader("📊 Accuracy Comparison")

fig,ax=plt.subplots(figsize=(8,4))
ax.bar(result["Model"],result["Accuracy"])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0,100)
plt.xticks(rotation=20)
st.pyplot(fig)

st.subheader("🧮 Confusion Matrix")
selected=st.selectbox("Select Model",result["Model"])
cm=cms[selected]
cm_df=pd.DataFrame(cm,
                   index=["Actual High","Actual Low"],
                   columns=["Pred High","Pred Low"])
st.dataframe(cm_df)

st.subheader("📥 Download Results")
csv=result.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Comparison CSV",
    csv,
    file_name="model_comparison.csv",
    mime="text/csv"
)

st.success("Model comparison completed successfully.")
