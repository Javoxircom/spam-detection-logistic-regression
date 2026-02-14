import joblib
import sys


def predict(message: str):
    # 1. Load trained artifacts
    model = joblib.load("models/spam_model.joblib")
    tfidf = joblib.load("models/tfidf.joblib")

    # 2. Transform input text
    X_tfidf = tfidf.transform([message])

    # 3. Predict class
    prediction = model.predict(X_tfidf)[0]

    # 4. Predict probability
    proba = model.predict_proba(X_tfidf)[0][1]  # probability of spam

    label = "SPAM" if prediction == 1 else "HAM"

    print("Message:")
    print(message)
    print("\nPrediction:")
    print(f"{label} (spam probability: {proba:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py \"your message here\"")
        sys.exit(1)

    message = sys.argv[1]
    predict(message)
