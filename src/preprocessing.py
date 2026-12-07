"""
Dataset loading and text cleaning for PhishGuard.

Responsibilities:
- Load the CSV.
- Handle missing values and duplicates.
- Normalise the label to 0 (legitimate) / 1 (phishing).
- Clean the email text.
"""

import html
import re

import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the dataset and return a DataFrame with exactly two columns:
    'text' and 'label' (0 = legitimate, 1 = phishing).
    """
    df = pd.read_csv(path)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Detect text column (support 'text' or 'body')
    text_col = "text" if "text" in df.columns else "body"
    label_col = "label"

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            "Dataset must contain a text/body column and a label column."
        )

    df = df[[text_col, label_col]].rename(
        columns={text_col: "text", label_col: "label"}
    )

    # Missing values
    df = df.dropna(subset=["text", "label"])

    # Duplicate emails
    df = df.drop_duplicates(subset=["text"])

    # Normalise labels: accept 0/1, phishing/legitimate, benign
    def _normalise_label(value):
        if pd.isna(value):
            return None
        value = str(value).strip().lower()
        if value in {"1", "phishing", "phish"}:
            return 1
        if value in {"0", "legitimate", "benign", "legit", "ham"}:
            return 0
        return None

    df["label"] = df["label"].apply(_normalise_label)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    return df.reset_index(drop=True)


def clean_text(text: str) -> str:
    """
    Lightweight cleaning:
    - unescape HTML entities
    - remove HTML tags
    - collapse whitespace
    - lowercase

    URLs and punctuation are kept because phishing emails often rely on
    urgent punctuation and suspicious links.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'clean_text' column."""
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)
    return df