from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from data_loader import load_spam_data
from sklearn.model_selection import train_test_split
import joblib
import os
def train_model(csv_path: str):
    # Load and clean the data
    X, y = load_spam_data(csv_path)
    # Split into training and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Logistic Regression model
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_tfidf, y_train)
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/spam_model.joblib")
    joblib.dump(tfidf, "models/tfidf.joblib")

    print("Model and TF-IDF vectorizer saved.")
    # Predictions
    y_pred = model.predict(X_test_tfidf)
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return model, tfidf

# Train the model and evaluate
model, tfidf = train_model("data/raw/spam.csv")
