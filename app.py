# import streamlit as st
# import pandas as pd
# import joblib
#
# # Load trained model
# model = joblib.load("fraud_detection_model.pkl")
#
# # App title
# st.set_page_config(page_title="💳 Fraud Detection System", page_icon="⚡", layout="centered")
# st.title("💳 Fraud Detection System")
# st.write("Enter transaction details below to predict whether it is **Fraudulent** or **Genuine**.")
#
# # Sidebar for transaction input
# st.sidebar.header("📝 Transaction Details")
# step = st.sidebar.number_input("Step (time step)", min_value=1, max_value=1000, value=200)
# t_type = st.sidebar.selectbox("Transaction Type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
# amount = st.sidebar.number_input("Amount", min_value=0.0, value=150000.0)
# oldbalanceOrg = st.sidebar.number_input("Old Balance Origin", min_value=0.0, value=200000.0)
# newbalanceOrig = st.sidebar.number_input("New Balance Origin", min_value=0.0, value=50000.0)
# oldbalanceDest = st.sidebar.number_input("Old Balance Destination", min_value=0.0, value=1000.0)
# newbalanceDest = st.sidebar.number_input("New Balance Destination", min_value=0.0, value=151000.0)
#
# # Create DataFrame from input
# new_data = pd.DataFrame([{
#     'step': step,
#     'type': t_type,
#     'amount': amount,
#     'oldbalanceOrg': oldbalanceOrg,
#     'newbalanceOrig': newbalanceOrig,
#     'oldbalanceDest': oldbalanceDest,
#     'newbalanceDest': newbalanceDest
# }])
#
# st.subheader("📊 Entered Transaction Data")
# st.write(new_data)
#
# # Predict
# if st.button("🔍 Predict Fraud"):
#     prediction = model.predict(new_data)
#     probability = model.predict_proba(new_data)[:, 1][0]
#
#     if prediction[0] == 1:
#         st.error(f"⚠️ Fraudulent Transaction Detected! (Probability: {probability:.2f})")
#     else:
#         st.success(f"✅ Genuine Transaction (Probability of Fraud: {probability:.2f})")


import streamlit as st
import pandas as pd
import joblib

# ==============================
# Load trained model
# ==============================
try:
    model = joblib.load("fraud_detection_model.pkl")
except FileNotFoundError:
    st.error("❌ Model file not found! Please make sure `fraud_detection_model.pkl` exists in your project folder.")
    st.stop()

# ==============================
# App Config
# ==============================
st.set_page_config(page_title="💳 Fraud Detection System", page_icon="⚡", layout="centered")

# Custom CSS styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(black);
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton>button {
        border-radius: 12px;
        background-color: #007BFF;
        color: white;
        font-weight: bold;
        padding: 10px 20px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #0056b3;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================
# App Title
# ==============================
st.title("💳 Fraud Detection System")
st.markdown("Enter transaction details below or **upload a file** to check multiple transactions 🚀")

# ==============================
# Sidebar for single transaction
# ==============================
st.sidebar.header("📝 Single Transaction Input")
step = st.sidebar.number_input("Step (time step)", min_value=1, max_value=1000, value=200)
t_type = st.sidebar.selectbox("Transaction Type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
amount = st.sidebar.number_input("Amount", min_value=0.0, value=150000.0)
oldbalanceOrg = st.sidebar.number_input("Old Balance Origin", min_value=0.0, value=200000.0)
newbalanceOrig = st.sidebar.number_input("New Balance Origin", min_value=0.0, value=50000.0)
oldbalanceDest = st.sidebar.number_input("Old Balance Destination", min_value=0.0, value=1000.0)
newbalanceDest = st.sidebar.number_input("New Balance Destination", min_value=0.0, value=151000.0)

# Create DataFrame
new_data = pd.DataFrame([{
    'step': step,
    'type': t_type,
    'amount': amount,
    'oldbalanceOrg': oldbalanceOrg,
    'newbalanceOrig': newbalanceOrig,
    'oldbalanceDest': oldbalanceDest,
    'newbalanceDest': newbalanceDest
}])

st.subheader("📊 Entered Transaction Data")
st.write(new_data)

# ==============================
# Predict single transaction
# ==============================
if st.button("🔍 Predict Fraud for Single Transaction"):
    prediction = model.predict(new_data)
    probability = model.predict_proba(new_data)[:, 1][0]

    if prediction[0] == 1:
        st.error(f"⚠️ Fraudulent Transaction Detected! (Fraud Probability: {probability:.2f})")
    else:
        st.success(f"✅ Genuine Transaction (Fraud Probability: {probability:.2f})")

# ==============================
# Upload CSV for bulk prediction
# ==============================
st.subheader("📂 Upload CSV for Bulk Transaction Check")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.write("📄 Uploaded Data Preview:")
    st.write(data.head())

    if st.button("🚀 Run Fraud Detection on Uploaded File"):
        preds = model.predict(data)
        probs = model.predict_proba(data)[:, 1]

        data["Prediction"] = ["Fraud" if p == 1 else "Genuine" for p in preds]
        data["Fraud_Probability"] = probs

        st.success("✅ Predictions Completed!")
        st.dataframe(data)

        # Option to download results
        csv = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv",
        )
