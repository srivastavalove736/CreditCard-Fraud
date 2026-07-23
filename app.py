import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from streamlit_lottie import st_lottie
import shap
import streamlit.components.v1 as components

# ---------------------------------------------------------
# 1. Page Config & CSS Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="FraudGuard AI | Major Project",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b132b 0%, #1c2541 50%, #0b132b 100%);
        color: #ffffff;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0d1b2a !important;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #38bdf8 !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] label {
        color: #ffffff !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
    }

    /* Input & Select Box Styling */
    div[data-baseweb="select"] > div, 
    div[data-baseweb="input"] > div,
    .stSelectbox div[role="button"] {
        background-color: #1e293b !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 8px !important;
    }

    p, span {
        font-size: 1.1rem !important;
        color: #f1f5f9 !important;
    }
    
    .stRadio label, .stNumberInput label, .stSelectbox label, .stTextInput label, .stSlider label {
        color: #38bdf8 !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
    }

    .main-header {
        font-size: 3rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }
    
    .sub-header {
        text-align: center;
        color: #94a3b8 !important;
        font-size: 1.2rem !important;
        margin-bottom: 20px;
    }
    
    div.stButton > button {
        background: linear-gradient(90deg, #2563eb, #3b82f6) !important;
        color: #ffffff !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        padding: 10px 24px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4) !important;
    }

    .fraud-alert {
        background-color: rgba(225, 29, 72, 0.25);
        border: 2px solid #f43f5e;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-top: 15px;
    }
    .fraud-alert h2 {
        color: #fb7185 !important;
        font-size: 1.8rem !important;
        font-weight: 800 !important;
    }
    
    .legit-alert {
        background-color: rgba(16, 185, 129, 0.25);
        border: 2px solid #10b981;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-top: 15px;
    }
    .legit-alert h2 {
        color: #34d399 !important;
        font-size: 1.8rem !important;
        font-weight: 800 !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. Helpers & Load Model
# ---------------------------------------------------------
def load_lottie_url(url: str):
    try:
        r = requests.get(url, timeout=3)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None

lottie_security = load_lottie_url("https://assets10.lottiefiles.com/packages/lf20_yzi134yq.json")

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("fraud_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler
    except Exception:
        return None, None

model, scaler = load_artifacts()

def show_shap_explanation(input_df, model):
    st.markdown("### 🔍 Model Decision Explanation (SHAP Waterfalls)")
    st.caption("Shows how individual transaction features shifted the risk score away from or toward fraud.")
    
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(input_df)
        
        fig, ax = plt.subplots(figsize=(8, 3))
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(bbox_inches='tight')
    except Exception as e:
        st.info("SHAP plot skipped or feature names mismatched.")

if model is None or scaler is None:
    st.error("⚠️ Model files (`fraud_model.pkl` / `scaler.pkl`) missing. Run `python train.py` first!")
    st.stop()

pca_features = [f"V{i}" for i in range(1, 29)]
feature_names = pca_features + ["scaled_amount", "scaled_time"]

# ---------------------------------------------------------
# 3. Header
# ---------------------------------------------------------
if lottie_security:
    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown("<div class='main-header'>🛡️ FraudGuard AI</div>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Real-Time Credit Card Fraud Detection System</div>", unsafe_allow_html=True)
    with h2:
        st_lottie(lottie_security, height=100, key="security_anim")
else:
    st.markdown("<div class='main-header'>🛡️ FraudGuard AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Real-Time Credit Card Fraud Detection System</div>", unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------
# 4. Sidebar Navigation & Admin Controls
# ---------------------------------------------------------
st.sidebar.markdown("## ⚙️ Control Panel")

app_mode = st.sidebar.selectbox(
    "Choose Mode:",
    [
        "📊 Interactive Demo Simulator",
        "📝 Single Transaction Entry",
        "📂 Batch CSV Processing",
        "📈 Live Analytics Dashboard"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Admin Controls")
# FEATURE 1: Threshold Slider
risk_threshold_pct = st.sidebar.slider(
    "Fraud Risk Threshold (%)",
    min_value=10,
    max_value=90,
    value=50,
    step=5,
    help="Transactions with risk equal to or above this percentage will be flagged as FRAUD."
)
risk_threshold = risk_threshold_pct / 100.0

# Helper function to plot feature importances
def show_feature_importance():
    st.markdown("#### 💡 Top 5 Influencing Features for Decision")
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-5:]
    
    fig, ax = plt.subplots(figsize=(6, 2.5))
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')
    
    ax.barh([feature_names[i] for i in top_idx], importances[top_idx], color="#38bdf8")
    ax.tick_params(colors='white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('white')
    ax.spines['bottom'].set_color('white')
    
    st.pyplot(fig)
# =========================================================
# ⬇️ STEP 3: Security Alert Helper Function
# =========================================================
def trigger_security_alert(amount, risk_score):
    """
    Displays a real-time UI toast notification and logs high-risk attempts.
    """
    st.toast(f"🚨 SECURITY ALERT: High-Risk Transaction Flagged (${amount:,.2f})", icon="⚠️")
    
    # Optional: If you want to simulate sending an automated log or alert message
    # print(f"[SECURITY EVENT LOG] Flagged Fraud - Amount: ${amount}, Score: {risk_score*100:.2f}%")
# ---------------------------------------------------------
# Mode 1: Interactive Demo Simulator
# ---------------------------------------------------------
if app_mode == "📊 Interactive Demo Simulator":
    st.markdown("## ⚡ Real-Time Fraud Assessment Simulator")
    
    col1, col2 = st.columns(2)
    with col1:
        scenario = st.radio(
            "Select Consumer Scenario:",
            ("Normal Daily Purchase", "Suspicious / Anomalous Transaction"),
            index=0
        )
    with col2:
        amount_input = st.number_input(
            "Transaction Amount ($)", 
            value=24.50 if scenario == "Normal Daily Purchase" else 2400.00,
            step=10.0
        )

    if st.button("🚀 Analyze Transaction Risk", type="primary", use_container_width=True):
        np.random.seed(42 if scenario == "Normal Daily Purchase" else 99)

        if scenario == "Normal Daily Purchase":
            v_vals = np.random.normal(0, 0.4, 28)
            time_val = 45000.0
        else:
            v_vals = np.random.normal(-2.5, 3.5, 28)
            time_val = 120000.0

        scaled_amount = scaler.transform([[amount_input]])[0][0]
        scaled_time = scaler.transform([[time_val]])[0][0]

        input_data = list(v_vals) + [scaled_amount, scaled_time]
        input_df = pd.DataFrame([input_data], columns=feature_names)

        fraud_prob = model.predict_proba(input_df)[0][1]
        is_fraud = fraud_prob >= risk_threshold

        st.markdown("### 📊 Prediction Metrics")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Amount", f"${amount_input:,.2f}")
        with m2:
            st.metric("Risk Score", f"{fraud_prob * 100:.1f}%")
        with m3:
            st.metric("Status", "HIGH RISK" if is_fraud else "APPROVED")

        if is_fraud:
            trigger_security_alert(amount_input, fraud_prob)
            st.markdown(f"""
                <div class="fraud-alert">
                    <h2>🚨 HIGH RISK FRAUD DETECTED</h2>
                    <p>Fraud Probability: <b>{fraud_prob*100:.2f}%</b> (Threshold: {risk_threshold_pct}%)</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="legit-alert">
                    <h2>✅ TRANSACTION APPROVED</h2>
                    <p>Fraud Probability: <b>{fraud_prob*100:.2f}%</b> (Threshold: {risk_threshold_pct}%)</p>
                </div>
            """, unsafe_allow_html=True)

        st.progress(float(fraud_prob))
        show_shap_explanation(input_df, model)
        # FEATURE 2: Explainable AI Plot
        show_feature_importance()

# ---------------------------------------------------------
# Mode 2: Single Transaction Entry
# ---------------------------------------------------------
elif app_mode == "📝 Single Transaction Entry":
    st.markdown("## 🛠️ Manual Feature Engineering Entry")

    c1, c2 = st.columns(2)
    amount = c1.number_input("Amount ($)", value=150.0)
    tx_time = c2.number_input("Time Elapsed (seconds)", value=50000.0)

    with st.expander("🔍 Adjust PCA Anonymized Vector (V1 - V28)", expanded=True):
        v_inputs = {}
        cols = st.columns(4)
        for idx, feat in enumerate(pca_features):
            with cols[idx % 4]:
                v_inputs[feat] = st.number_input(feat, value=0.0, step=0.1)

    if st.button("Evaluate Entry", type="primary", use_container_width=True):
        scaled_amount = scaler.transform([[amount]])[0][0]
        scaled_time = scaler.transform([[tx_time]])[0][0]

        input_data = [v_inputs[f] for f in pca_features] + [scaled_amount, scaled_time]
        input_df = pd.DataFrame([input_data], columns=feature_names)

        fraud_prob = model.predict_proba(input_df)[0][1]
        is_fraud = fraud_prob >= risk_threshold

        st.markdown("### 📊 Prediction Result")
        if is_fraud:
            trigger_security_alert(amount, fraud_prob)
            st.markdown(f"""
                <div class="fraud-alert">
                    <h2>🚨 HIGH RISK FRAUD DETECTED</h2>
                    <p>Fraud Probability: <b>{fraud_prob*100:.2f}%</b> (Threshold: {risk_threshold_pct}%)</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="legit-alert">
                    <h2>✅ TRANSACTION APPROVED</h2>
                    <p>Fraud Probability: <b>{fraud_prob*100:.2f}%</b> (Threshold: {risk_threshold_pct}%)</p>
                </div>
            """, unsafe_allow_html=True)
            
        show_feature_importance()
        show_shap_explanation(input_df, model)

# ---------------------------------------------------------
# Mode 3: FEATURE 3 - Batch CSV Processing
# ---------------------------------------------------------
elif app_mode == "📂 Batch CSV Processing":
    st.markdown("## 📂 Batch Transaction Processing")
    st.write("Upload a CSV dataset containing `Time`, `Amount`, and `V1`-`V28` columns to analyze all rows at once.")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("### 📄 Dataset Preview:", batch_df.head(5))

        if st.button("⚡ Run Batch Fraud Assessment", type="primary"):
            with st.spinner("Processing batch transactions..."):
                # Scale Amount and Time
                scaled_amounts = scaler.transform(batch_df[['Amount']])
                scaled_times = scaler.transform(batch_df[['Time']])

                eval_df = batch_df[pca_features].copy()
                eval_df["scaled_amount"] = scaled_amounts
                eval_df["scaled_time"] = scaled_times

                # Predict
                probs = model.predict_proba(eval_df[feature_names])[:, 1]
                batch_df["Fraud Probability (%)"] = np.round(probs * 100, 2)
                batch_df["Status"] = np.where(probs >= risk_threshold, "HIGH RISK", "APPROVED")

                st.success("Batch Analysis Complete!")
                
                # Show Summary Metrics
                b1, b2, b3 = st.columns(3)
                b1.metric("Total Processed", len(batch_df))
                b2.metric("Approved", len(batch_df[batch_df['Status'] == "APPROVED"]))
                b3.metric("Flagged Fraud", len(batch_df[batch_df['Status'] == "HIGH RISK"]))

                st.dataframe(batch_df[["Time", "Amount", "Fraud Probability (%)", "Status"]])

                # Download Export
                csv_data = batch_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Fraud Report",
                    data=csv_data,
                    file_name="batch_fraud_assessment.csv",
                    mime="text/csv"
                )

# ---------------------------------------------------------
# Mode 4: FEATURE 4 - Live Analytics Dashboard
# ---------------------------------------------------------
elif app_mode == "📈 Live Analytics Dashboard":
    st.markdown("## 📈 Live System Fraud Metrics & Risk Analytics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Scanned Today", "1,248", "+12")
    col2.metric("Approved Transactions", "1,210", "96.9%")
    col3.metric("Flagged Frauds", "38", "3.1%", delta_color="inverse")
    col4.metric("Avg Fraud Amount", "$1,420.50")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### Risk Distribution")
        fig_pie = px.pie(
            names=["Approved", "High Risk Fraud"],
            values=[1210, 38],
            color_discrete_sequence=["#10b981", "#f43f5e"]
        )
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#ffffff")
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        st.markdown("### Hourly Transaction Volume")
        df_line = pd.DataFrame({
            "Hour": [f"{i}:00" for i in range(8, 18)],
            "Legitimate": [100, 120, 150, 180, 200, 170, 140, 110, 90, 50],
            "Fraud": [2, 1, 4, 8, 3, 5, 2, 6, 4, 3]
        })
        fig_line = px.line(df_line, x="Hour", y=["Legitimate", "Fraud"], color_discrete_sequence=["#38bdf8", "#f43f5e"])
        fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#ffffff")
        st.plotly_chart(fig_line, use_container_width=True)