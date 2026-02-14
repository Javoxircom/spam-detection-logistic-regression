import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from data_loader import load_spam_data


def evaluate():
    # 1. Load saved model and vectorizer
    model = joblib.load("models/spam_model.joblib")
    tfidf = joblib.load("models/tfidf.joblib")

    # 2. Load data
    X, y = load_spam_data("data/raw/spam.csv")

    # 3. Split data (same parameters as training!)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 4. Transform test data
    X_test_tfidf = tfidf.transform(X_test)

    # 5. Predict
    y_pred = model.predict(X_test_tfidf)

    # 6. Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # 7. Output
    print("Evaluation Results")
    print("------------------")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate()
