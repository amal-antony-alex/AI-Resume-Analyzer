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

if __package__:
    from training.generate_dataset import experience_templates
else:
    from generate_dataset import experience_templates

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
    return _fit_and_score(train_text, train_labels, test_text, test_labels, max_features)


def _fit_and_score(
    train_text: pd.Series,
    train_labels: pd.Series,
    test_text: pd.Series,
    test_labels: pd.Series,
    max_features: int,
) -> tuple[dict, dict]:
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
        "train_rows": len(train_labels),
        "test_rows": len(test_labels),
        "classification_report": classification_report(
            test_labels, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": model.classes_.tolist(),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=model.classes_).tolist(),
        "most_frequent_baseline_accuracy": float(np.mean(baseline_predictions == test_labels)),
        "model_accuracy": float(np.mean(predictions == test_labels)),
    }
    return {"model": model, "vectorizer": vectorizer}, metrics


def _experience_template_indices(dataset: pd.DataFrame) -> pd.Series:
    """Identify the generated phrase template used by each synthetic record."""
    indices: list[int] = []
    for row in dataset.itertuples():
        first_line = row.resume_text.lstrip().splitlines()[0].strip()
        templates = experience_templates[row.experience_level]
        template_index = next(
            (
                index
                for index, template in enumerate(templates)
                if first_line == f"{template.format(row.job_role.lower())}."
            ),
            None,
        )
        if template_index is None:
            raise ValueError("Synthetic resume does not match a known experience template")
        indices.append(template_index)
    return pd.Series(indices, index=dataset.index)


def _evaluate_classifier_stress(dataset: pd.DataFrame) -> dict[str, dict]:
    """Measure how synthetic classifiers behave when generator shortcuts are removed."""
    template_indices = _experience_template_indices(dataset)
    held_out_index = len(next(iter(experience_templates.values()))) - 1
    held_out = template_indices == held_out_index
    experience_artifacts, experience_metrics = _fit_and_score(
        dataset.loc[~held_out, "resume_text"],
        dataset.loc[~held_out, "experience_level"],
        dataset.loc[held_out, "resume_text"],
        dataset.loc[held_out, "experience_level"],
        max_features=3000,
    )
    del experience_artifacts

    # The generator puts the target role in the first sentence. Remove that cue
    # before the role stress split so the classifier must use the synthetic skills.
    role_blind_text = dataset["resume_text"].map(lambda text: text.partition("\n")[2].strip())
    train_index, test_index = train_test_split(
        dataset.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=dataset["job_role"],
    )
    role_artifacts, role_metrics = _fit_and_score(
        role_blind_text.loc[train_index],
        dataset.loc[train_index, "job_role"],
        role_blind_text.loc[test_index],
        dataset.loc[test_index, "job_role"],
        max_features=5000,
    )
    del role_artifacts

    return {
        "evaluation_scope": (
            "Synthetic stress tests only. Experience testing holds out one generated wording template per class. "
            "Role testing removes the generated sentence that names the target role. Neither test estimates real-resume performance."
        ),
        "experience_unseen_template": {
            "held_out_template_index": held_out_index,
            "held_out_template_by_class": {
                level: templates[held_out_index].format("{job_role}")
                for level, templates in experience_templates.items()
            },
            **experience_metrics,
        },
        "job_role_without_role_name_sentence": {
            "removed_text": "First generated sentence containing the role name",
            **role_metrics,
        },
    }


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
    stress_metrics = _evaluate_classifier_stress(dataset)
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
        "dataset_rows": len(dataset),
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
        "synthetic_stress_tests": stress_metrics,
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
        "template_held_out_experience_accuracy": stress_metrics["experience_unseen_template"][
            "model_accuracy"
        ],
        "role_without_name_sentence_accuracy": stress_metrics["job_role_without_role_name_sentence"][
            "model_accuracy"
        ],
        "warning": report["evaluation_scope"],
    }, indent=2))
    return report


if __name__ == "__main__":
    train_and_evaluate()
