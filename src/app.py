import streamlit as st
import joblib


# -----------------------------
# Load model and vectorizer
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/spam_model.joblib")
    tfidf = joblib.load("models/tfidf.joblib")
    return model, tfidf


model, tfidf = load_artifacts()


# -----------------------------
# UI
# -----------------------------
st.title("📩 Spam Detection App")
st.write("Enter a message below to check whether it is **Spam** or **Ham**.")

message = st.text_area("Message", height=150)

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        # Transform text
        X_tfidf = tfidf.transform([message])

        # Prediction
        prediction = model.predict(X_tfidf)[0]
        probability = model.predict_proba(X_tfidf)[0][1]

        # Output
        if prediction == 1:
            st.error(f"🚨 SPAM detected (probability: {probability:.2f})")
        else:
            st.success(f"✅ HAM (not spam) (spam probability: {probability:.2f})")
