"""
Train and evaluate PhishGuard models.

- Splits the data BEFORE fitting TF-IDF to prevent data leakage.
- Compares Multinomial Naive Bayes, Decision Tree and KNN (with SVD).
- Saves the best pipeline and all evaluation artefacts.
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend for Streamlit / servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import load_dataset, preprocess_dataframe

DATASET_PATH = os.path.join("dataset", "phishing_legit_dataset_KD_10000.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def build_pipelines() -> dict:
    """
    Return a dictionary of named sklearn Pipelines.

    Each pipeline contains its own TfidfVectorizer so that fitting is done
    only on the training split.
    """
    tfidf_params = dict(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words=None,   # keep stopwords; phishing cues can appear in them
    )

    nb = Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf", MultinomialNB()),
    ])

    dt = Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf", DecisionTreeClassifier(random_state=42, max_depth=50)),
    ])

    # KNN on sparse TF-IDF is expensive; use TruncatedSVD + scaling.
    knn = Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("svd", TruncatedSVD(n_components=100, random_state=42)),
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ])

    return {"Naive Bayes": nb, "Decision Tree": dt, "KNN": knn}


def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test):
    """Fit the pipeline and return (fitted_pipeline, metrics_dict)."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return pipeline, metrics


def plot_class_distribution(df: pd.DataFrame):
    plt.figure(figsize=(6, 4))
    sns.countplot(x="label", data=df, palette=["#2ecc71", "#e74c3c"])
    plt.xticks([0, 1], ["Legitimate", "Phishing"])
    plt.title("Dataset class distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of emails")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "class_distribution.png"))
    plt.close()


def plot_model_comparison(results: dict):
    metrics = ["accuracy", "precision", "recall", "f1"]
    names = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(names):
        vals = [results[name][m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=name)

    ax.set_xticks(x + width)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "model_comparison.png"))
    plt.close()


def plot_confusion_matrices(results: dict):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, metrics) in zip(axes, results.items()):
        cm = np.array(metrics["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Legit", "Phish"],
            yticklabels=["Legit", "Phish"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrices.png"))
    plt.close()


def main():
    print("Loading dataset …")
    df = load_dataset(DATASET_PATH)
    df = preprocess_dataframe(df)

    X = df["clean_text"].to_numpy(dtype=object)
    y = df["label"].to_numpy(dtype=int)

    print(f"Dataset size after cleaning: {len(df)}")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")

    # Split BEFORE fitting TF-IDF – this prevents data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    pipelines = build_pipelines()
    results = {}
    trained_models = {}

    for name, pipe in pipelines.items():
        print(f"\nTraining {name} …")
        pipe, metrics = evaluate_model(
            name, pipe, X_train, X_test, y_train, y_test
        )
        trained_models[name] = pipe
        results[name] = metrics

        print(
            f"  Accuracy : {metrics['accuracy']:.4f}\n"
            f"  Precision: {metrics['precision']:.4f}\n"
            f"  Recall   : {metrics['recall']:.4f}\n"
            f"  F1-score : {metrics['f1']:.4f}"
        )

    # Select the best model with priority on phishing recall, then F1.
    best_name = max(results, key=lambda k: (results[k]["recall"], results[k]["f1"]))
    print(f"\nBest model selected: {best_name}")

    # Save the best pipeline
    model_path = os.path.join(MODEL_DIR, "phishguard_pipeline.joblib")
    joblib.dump(trained_models[best_name], model_path)
    print(f"Saved best pipeline to {model_path}")

    # Save evaluation artefacts for the Streamlit app
    evaluation = {
        "results": results,
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "class_distribution": {
            "legitimate": int((df["label"] == 0).sum()),
            "phishing": int((df["label"] == 1).sum()),
        },
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    joblib.dump(evaluation, os.path.join(MODEL_DIR, "evaluation_results.joblib"))

    plot_class_distribution(df)
    plot_model_comparison(results)
    plot_confusion_matrices(results)
    print("Saved evaluation plots.")


if __name__ == "__main__":
    main()