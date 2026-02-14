import pandas as pd
from typing import Tuple


def load_spam_data(
    csv_path: str
) -> Tuple[pd.Series, pd.Series]:
    """
    Load and clean the SMS Spam dataset.

    Parameters
    ----------
    csv_path : str
        Path to raw spam CSV file.

    Returns
    -------
    X : pd.Series
        Text messages.
    y : pd.Series
        Binary labels (0 = ham, 1 = spam).
    """

    # Load raw data
    df = pd.read_csv(csv_path, encoding="latin-1")

    # Keep only relevant columns (Kaggle dataset has extra junk columns)
    df = df[["v1", "v2"]]

    # Rename columns for clarity
    df.columns = ["label", "text"]

    # Encode labels
    label_map = {"ham": 0, "spam": 1}
    df["label"] = df["label"].map(label_map)

    # Basic sanity checks
    if df["label"].isnull().any():
        raise ValueError("Found unmapped labels in dataset")

    if df["text"].isnull().any():
        raise ValueError("Found missing text messages")

    X = df["text"]
    y = df["label"]

    return X, y
