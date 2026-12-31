import pandas as pd

from training.generate_dataset import generate_dataset
import training.train_models as training
from training.train_models import _evaluate_target


def test_generated_dataset_is_reproducible_and_balanced():
    first = generate_dataset(seed=42)
    second = generate_dataset(seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["resume_text", "job_role", "experience_level"]
    assert len(first) == 255
    assert first["job_role"].value_counts().to_dict() == {
        "Data Science": 51,
        "Web Development": 51,
        "Android Development": 51,
        "IOS Development": 51,
        "UI-UX": 51,
    }
    assert first["experience_level"].value_counts().to_dict() == {
        "Fresher": 85,
        "Intermediate": 85,
        "Experienced": 85,
    }


def test_holdout_evaluation_includes_report_confusion_and_baseline():
    dataset = generate_dataset()
    _, metrics = _evaluate_target(dataset["resume_text"], dataset["job_role"], 5000)
    assert metrics["test_rows"] == 51
    assert metrics["classification_report"]["macro avg"]["f1-score"] >= 0.0
    assert len(metrics["confusion_matrix"]) == 5
    assert 0.0 <= metrics["most_frequent_baseline_accuracy"] <= 1.0


def test_training_writes_reproducible_artifacts_and_evaluation_report(tmp_path, monkeypatch):
    dataset_path = tmp_path / "resume_dataset.csv"
    model_dir = tmp_path / "models"
    generate_dataset().to_csv(dataset_path, index=False)
    monkeypatch.setattr(training, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(training, "MODEL_DIR", model_dir)

    report = training.train_and_evaluate()

    assert report["dataset_generation"]["seed"] == 42
    assert report["training_settings"]["classifier"] == "LogisticRegression"
    assert report["versions"]["scikit_learn"]
    assert report["job_role"]["confusion_matrix"]
    assert (model_dir / "evaluation.json").is_file()
    assert (model_dir / "job_role_model.pkl").is_file()
    assert (model_dir / "experience_model.pkl").is_file()
