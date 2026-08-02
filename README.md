# Credit Card Fraud Detection

A Streamlit app that analyzes credit card transactions and predicts whether they're likely fraudulent, with a real-time risk score.

## 🔧 Tech Stack
- Python
- Scikit-learn (RandomForestClassifier)
- Streamlit

## 🧠 How It Works
1. A sample of the credit card fraud dataset is loaded and used to train a `RandomForestClassifier`.
2. The user enters transaction details: amount, type (Online/POS/ATM), location (Local/International), hour, and whether it's a new device.
3. The model outputs a fraud probability, converted into a **Risk Score (%)** and risk level (Low / Medium / High).
4. A transaction summary and model accuracy are also displayed.

## 🚀 Live Demo
[Try it here](https://creditcardfrauddetection-5mycmfhgndjuunhwtemumv.streamlit.app/)

## ▶️ Run Locally
```bash
git clone https://github.com/Dhruvika16/credit_card_fraud_detection.git
cd credit_card_fraud_detection
pip install -r requirements.txt
streamlit run app.py
```

## 📄 License
Open source and free to use.
