"""Train and evaluate demo classifiers on the synthetic project dataset."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_DIR / "data" / "resume_dataset.csv"
MODEL_DIR = PROJECT_DIR / "models"
RANDOM_STATE = 42


def _evaluate_target(texts: pd.Series, labels: pd.Series, max_features: int) -> tuple[dict, dict]:
    train_text, test_text, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
    train_vectors = vectorizer.fit_transform(train_text)
    test_vectors = vectorizer.transform(test_text)

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(train_vectors, train_labels)
    predictions = model.predict(test_vectors)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_vectors, train_labels)
    baseline_predictions = baseline.predict(test_vectors)

    metrics = {
        "test_rows": int(len(test_labels)),
        "classification_report": classification_report(
            test_labels, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": model.classes_.tolist(),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=model.classes_).tolist(),
        "most_frequent_baseline_accuracy": float(np.mean(baseline_predictions == test_labels)),
        "model_accuracy": float(np.mean(predictions == test_labels)),
    }
    return {"model": model, "vectorizer": vectorizer}, metrics


def train_and_evaluate() -> dict:
    """Train reproducible models and save artifacts plus a synthetic-data report."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
    dataset = pd.read_csv(DATASET_PATH).dropna(subset=["resume_text", "job_role", "experience_level"])
    required_columns = {"resume_text", "job_role", "experience_level"}
    if not required_columns.issubset(dataset.columns):
        raise ValueError(f"Dataset must contain columns {sorted(required_columns)}")
    if dataset.empty:
        raise ValueError("Dataset has no usable rows")

    role_artifacts, role_metrics = _evaluate_target(
        dataset["resume_text"], dataset["job_role"], max_features=5000
    )
    experience_artifacts, experience_metrics = _evaluate_target(
        dataset["resume_text"], dataset["experience_level"], max_features=3000
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(role_artifacts["model"], MODEL_DIR / "job_role_model.pkl")
    joblib.dump(role_artifacts["vectorizer"], MODEL_DIR / "job_role_vectorizer.pkl")
    joblib.dump(experience_artifacts["model"], MODEL_DIR / "experience_model.pkl")
    joblib.dump(experience_artifacts["vectorizer"], MODEL_DIR / "experience_vectorizer.pkl")

    dataset_hash = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    report = {
        "evaluation_scope": "Synthetic template data only. Metrics are not evidence of real-resume performance.",
        "dataset_path": "data/resume_dataset.csv",
        "dataset_sha256": dataset_hash,
        "dataset_rows": int(len(dataset)),
        "dataset_unique_texts": int(dataset["resume_text"].nunique()),
        "dataset_generation": {
            "script": "training/generate_dataset.py",
            "seed": 42,
            "rows_per_role_experience_pair": 17,
        },
        "split": {"strategy": "stratified random holdout", "test_size": 0.2, "random_state": RANDOM_STATE},
        "training_settings": {
            "classifier": "LogisticRegression",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
            "role_vectorizer_max_features": 5000,
            "experience_vectorizer_max_features": 3000,
            "stop_words": "english",
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "job_role": role_metrics,
        "experience_level": experience_metrics,
    }
    (MODEL_DIR / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({
        "dataset_rows": report["dataset_rows"],
        "job_role_accuracy": role_metrics["model_accuracy"],
        "job_role_baseline_accuracy": role_metrics["most_frequent_baseline_accuracy"],
        "experience_accuracy": experience_metrics["model_accuracy"],
        "experience_baseline_accuracy": experience_metrics["most_frequent_baseline_accuracy"],
        "warning": report["evaluation_scope"],
    }, indent=2))
    return report


if __name__ == "__main__":
    train_and_evaluate()
