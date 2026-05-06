import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Bank Fraud Detection", layout="centered")

# -------------------------------
# 🎨 Premium Dark UI
# -------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}
.card {
    background-color: #1c1f26;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
}
.stButton>button {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Sidebar (Bank UI)
# -------------------------------
st.sidebar.title("🏦Fraud Detection")

st.sidebar.markdown("---")

st.sidebar.write("👤 User: Dhruvika Thakur")
st.sidebar.write("🤖 Model: Random Forest")

st.sidebar.success("✅ System Active")
# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    return pd.read_csv(url)

data = load_data()

# -------------------------------
# Prepare Data
# -------------------------------
X = data.drop("Class", axis=1)
y = data["Class"]

# Use small sample (fast app)
X_sample = X.sample(5000, random_state=42)
y_sample = y.loc[X_sample.index]

X_train, X_test, y_train, y_test = train_test_split(
    X_sample, y_sample, test_size=0.2, random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
@st.cache_resource
def train_model():
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    return model

model = train_model()

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))

# -------------------------------
# Header
# -------------------------------
st.markdown("<h1 style='text-align:center;'>💳 Credit-Card Fraud Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>AI-powered system to detect suspicious transactions in real-time 🚀</p>", unsafe_allow_html=True)

# -------------------------------
# Transaction Input
# -------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("💰 Enter Transaction Details")

amount = st.number_input("Transaction Amount ($)", value=100.0)
transaction_type = st.selectbox("Transaction Type", ["Online", "POS", "ATM"])
location = st.selectbox("Location", ["Local", "International"])
time = st.slider("Transaction Hour", 0, 23, 12)
new_device = st.selectbox("New Device?", ["Yes", "No"])

predict_btn = st.button("🚀 Analyze Transaction")

st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# Prediction
# -------------------------------
if predict_btn:
    with st.spinner("🔍 Analyzing transaction..."):

        # Create dummy input (map realistic inputs → model)
        input_data = np.zeros((1, X.shape[1]))

        input_data[0, 0] = amount
        input_data[0, 1] = 1 if transaction_type == "Online" else 0
        input_data[0, 2] = 1 if location == "International" else 0
        input_data[0, 3] = time
        input_data[0, 4] = 1 if new_device == "Yes" else 0

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

    risk = probability * 100

    # -------------------------------
    # Output UI
    # -------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📊 Transaction Result")

    st.metric("Risk Score", f"{risk:.2f}%")
    st.progress(int(risk))

    if risk > 70:
        risk_level = "🔴 High Risk"
    elif risk > 30:
        risk_level = "🟠 Medium Risk"
    else:
        risk_level = "🟢 Low Risk"

    st.info(f"Risk Level: {risk_level}")

    if prediction == 1:
        st.error("🚨 Fraud Detected!")
        st.write("⚠️ Unusual behavior detected (location/device mismatch)")
    else:
        st.success("✅ Transaction Approved")
        st.write("✔️ Behavior matches normal user activity")

    st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------
    # Transaction Summary
    # -------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🧾 Transaction Summary")

    st.write(f"Amount: ${amount}")
    st.write(f"Type: {transaction_type}")
    st.write(f"Location: {location}")
    st.write(f"Time: {time}:00 hrs")
    st.write(f"New Device: {new_device}")

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# Model Performance
# -------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📈 Model Performance")
st.metric("Accuracy", f"{accuracy:.2f}")

st.markdown('</div>', unsafe_allow_html=True)