import streamlit as st
import pandas as pd
import time
from model_pipeline import get_model
from data_handler import get_stream
from river import metrics

# 1. Page Configuration & Styling
st.set_page_config(page_title="FraudGuard AI", layout="wide", page_icon="🛡️")

# Custom CSS for a sleek look
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stMetric { background-color: #1f2937; padding: 15px; border-radius: 10px; border: 1px solid #374151; }
    .stAlert { border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

# 2. Sidebar Configuration
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2092/2092663.png", width=100)
    st.title("Settings")
    sim_speed = st.slider("Simulation Speed", 0.0, 0.5, 0.01)
    threshold = st.slider("Fraud Threshold", 0.5, 0.99, 0.85)
    max_rows = st.number_input("Max Transactions", value=10000, step=1000)
    st.divider()
    st.info("This engine uses Online Learning (Hoeffding Trees) to detect fraud in real-time streams.")

# 3. Main Interface Header
st.title(" FraudGuard AI: Real-Time Detection")
st.caption("Monitoring live transaction streams for anomalous patterns using adaptive ML.")

# 4. Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = get_model()
    st.session_state.data_stream = get_stream('creditcard.csv')
    st.session_state.metric = metrics.ROCAUC()
    st.session_state.count = 0
    st.session_state.history = []

# 5. Dashboard Layout (Metrics at top)
m1, m2, m3 = st.columns(3)
auc_placeholder = m1.empty()
count_placeholder = m2.empty()
status_placeholder = m3.empty()

# Layout (Charts on left, Alerts on right)
chart_col, alert_col = st.columns([2, 1])

with chart_col:
    st.subheader("Model Performance (ROCAUC)")
    chart_placeholder = st.empty()

with alert_col:
    st.subheader("Live Alerts")
    alert_log = st.container(height=400)

# 6. The Execution Loop
if st.button('Start Detection', use_container_width=True):
    for x, y in st.session_state.data_stream:
        # ML Logic
        y_prob = st.session_state.model.predict_proba_one(x)
        
        # Training (with the manual boosting trick)
        if y == 1:
            for _ in range(50): st.session_state.model.learn_one(x, y)
        else:
            st.session_state.model.learn_one(x, y)
        
        st.session_state.metric.update(y, y_prob)
        st.session_state.count += 1
        
        # UI Updates
        if st.session_state.count % 20 == 0:
            current_auc = st.session_state.metric.get()
            
            # Update Metrics
            auc_placeholder.metric("ROCAUC", f"{current_auc:.4f}", f"{current_auc-0.5:.4f}", delta_color="normal")
            count_placeholder.metric("Total Scanned", f"{st.session_state.count:,}")
            status_placeholder.metric("System Status", "RUNNING", delta="Healthy")

            # Update Plot
            st.session_state.history.append(current_auc)
            chart_placeholder.line_chart(st.session_state.history, height=350)
            
            # Check for high-risk alerts
            fraud_prob = y_prob.get(1, 0)
            if fraud_prob >= threshold:
                alert_log.warning(f"ID #{st.session_state.count}: Fraud Risk {fraud_prob:.1%}")
            
            time.sleep(sim_speed)
        
        if st.session_state.count >= max_rows:
            st.success("Analysis Complete.")
            break