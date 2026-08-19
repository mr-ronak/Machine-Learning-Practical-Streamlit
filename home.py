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

    /* List item spacing */
    .tech-list {
        list-style-type: none;
        padding-left: 0;
    }
    
    .tech-list li {
        padding: 6px 0;
        color: #94a3b8;
        font-size: 0.95rem;
    }

    .tech-list li::before {
        content: "▹";
        color: #6366f1;
        margin-right: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Header
# ==========================================================
st.markdown("<h1 class='gradient-title' style='font-size: 2.8rem; margin-bottom: 0px;'>🤖 Machine Learning Practical Dashboard</h1>", unsafe_allow_html=True)

st.markdown("""
<p style='color: #94a3b8; font-size: 1.1rem; margin-top: 10px;'>
Welcome to the interactive <b>Machine Learning Portfolio</b>. Built using 
<span style='color: #a5b4fc;'>Python</span>, <span style='color: #a5b4fc;'>Streamlit</span>, 
<span style='color: #a5b4fc;'>Pandas</span>, <span style='color: #a5b4fc;'>NumPy</span>, 
<span style='color: #a5b4fc;'>Matplotlib</span>, and <span style='color: #a5b4fc;'>Scikit-Learn</span>.
</p>
""", unsafe_allow_html=True)

st.divider()

# ==========================================================
# Developer Information
# ==========================================================
st.markdown("<h2 class='gradient-title' style='font-size: 1.8rem;'>👨‍💻 Developer Information</h2>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="css-card">
        <h3 class="gradient-text-teal" style="margin-top:0;">👤 Developer Profile</h3>
        <p><b>Name:</b> Ronak Parmar</p>
        <p><b>Course:</b> Master of Computer Applications (MCA)</p>
        <p><b>Institute:</b> LDRP Institute of Technology & Research</p>
        <p style="margin-bottom:0;"><b>Project:</b> Machine Learning Practical Application</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="css-card">
        <h3 class="gradient-text-purple" style="margin-top:0;">⚡ Key Features</h3>
        <ul class="tech-list">
            <li>Interactive & Responsive Dashboard</li>
            <li>Core Machine Learning Algorithms Implementation</li>
            <li>Exploratory Data Analysis & Cleaning</li>
            <li>Dynamic Visualizations & Correlation Matrices</li>
            <li>Classification, Regression & Clustering Models</li>
            <li>External API Integration</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# Completed Practicals
# ==========================================================
st.markdown("<h2 class='gradient-title' style='font-size: 1.8rem;'>📚 Completed Practicals</h2>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="css-card">
        <h3 style="color: #38bdf8; margin-top: 0;">📊 Data Analysis</h3>
        <ul class="tech-list">
            <li>Job Application Form</li>
            <li>Dataset Display</li>
            <li>Data Visualization</li>
            <li>Data Cleaning</li>
            <li>Correlation Matrix</li>
            <li>Read API Integration</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="css-card">
        <h3 style="color: #f472b6; margin-top: 0;">🤖 Machine Learning</h3>
        <ul class="tech-list">
            <li>Linear Regression & Logistic Regression</li>
            <li>Decision Tree & Random Forest Classifier</li>
            <li>K-Means Clustering (Unsupervised)</li>
            <li>KNN Classifier & Naive Bayes</li>
            <li>Support Vector Machine (SVM)</li>
            <li>Model Comparison Dashboard</li>
            <li>🚢 Titanic ML Assignment</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ==========================================================
# Technologies & ML Modules
# ==========================================================
st.markdown("<h2 class='gradient-title' style='font-size: 1.8rem;'>🛠 Technologies & Algorithms</h2>", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="css-card">
        <h4 style="color: #818cf8; margin-top:0;">⚙️ Core & Data</h4>
        <ul class="tech-list">
            <li>Python 3.x</li>
            <li>Streamlit</li>
            <li>Pandas</li>
            <li>NumPy</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="css-card">
        <h4 style="color: #34d399; margin-top:0;">📈 Visualization</h4>
        <ul class="tech-list">
            <li>Matplotlib</li>
            <li>Seaborn</li>
            <li>Plotly / Native Charts</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="css-card">
        <h4 style="color: #fbbf24; margin-top:0;">🧠 Machine Learning</h4>
        <ul class="tech-list">
            <li>Scikit-Learn</li>
            <li>Supervised Models</li>
            <li>Unsupervised Models</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ==========================================================
# Project Statistics
# ==========================================================
st.markdown("<h2 class='gradient-title' style='font-size: 1.8rem;'>📊 Project Statistics</h2>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Total Pages", "16")
m2.metric("ML Algorithms", "14 Models")
m3.metric("Primary Dataset", "Toyota.csv")
m4.metric("Status", "Completed ✅")

# ==========================================================
# Sidebar Navigation
# ==========================================================
st.sidebar.markdown("<h2 style='color: #818cf8;'>📂 Navigation</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Select a module below to inspect:")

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
    "🏆 Model Comparison",
    "🚢 Titanic ML Assignment"
]

selected_page = st.sidebar.radio("", pages, label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.caption("🚀 Built for MCA Practical Submission")

# ==========================================================
# Footer
# ==========================================================
st.divider()

st.markdown(
    """
    <div style="text-align: center; color: #64748b; padding: 20px 0;">
        <p style="margin-bottom: 4px; font-weight: 600; color: #94a3b8;">🤖 Machine Learning Practical Dashboard</p>
        <p style="font-size: 0.85rem; margin-bottom: 4px;">Developed by <b style="color: #cbd5e1;">Ronak Parmar</b> | MCA — LDRP Institute of Technology & Research</p>
        <p style="font-size: 0.8rem; color: #475569;">Python • Streamlit • Scikit-Learn • Pandas • NumPy • Matplotlib</p>
        <p style="font-size: 0.8rem; color: #475569; margin-top: 10px;">© 2026 All Rights Reserved.</p>
    </div>
    """,
    unsafe_allow_html=True
)