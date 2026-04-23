import streamlit as st
import pandas as pd
import pickle
import numpy as np

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open('fraud_model.pkl', 'rb'))

st.set_page_config(page_title="Fraud Detection", layout="centered")

st.title("💳 Fraud Detection (Smart Dashboard)")

st.write("Enter key details only 👇")

# =========================
# IMPORTANT FEATURES ONLY
# =========================
amount = st.number_input("💰 Transaction Amount", min_value=0.0, value=100.0)
time = st.number_input("⏱ Transaction Time", min_value=0.0, value=10000.0)

# =========================
# AUTO GENERATE FULL INPUT
# =========================
# Create full feature vector (30 features assumed)
input_data = np.zeros(30)

# Assign known features (adjust index if needed)
input_data[0] = time      # Time
input_data[-1] = amount   # Amount

# =========================
# PREDICTION
# =========================
if st.button("🚀 Predict"):
    prediction = model.predict([input_data])[0]
    prob = model.predict_proba([input_data])[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"🚨 Fraud Detected (Risk: {prob:.2%})")

        st.markdown("### ⚠️ Suggestions:")
        st.write("""
        - Verify transaction with customer  
        - Block card temporarily  
        - Enable OTP verification  
        - Flag account for monitoring  
        """)

    else:
        st.success(f"✅ Legitimate Transaction (Confidence: {1-prob:.2%})")

        st.markdown("### 👍 Suggestions:")
        st.write("""
        - Transaction is safe  
        - No action needed  
        - Continue monitoring normally  
        """)