import pandas as pd
import pytest

import training.train_models as training
from training.evaluate_skill_benchmark import (
    evaluate_benchmark,
    score_requirement_classification,
)
from training.evaluate_synthetic_classifier_stress import (
    evaluate_synthetic_classifier_stress,
)
from training.evaluate_synthetic_skill_cases import evaluate_synthetic_cases
from training.generate_dataset import generate_dataset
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


def test_synthetic_classifier_stress_reports_each_class_and_errors():
    report = evaluate_synthetic_classifier_stress()

    assert "Synthetic stress tests only" in report["evaluation_scope"]
    experience = report["experience_unseen_template"]
    assert experience["test_rows"] == 91
    assert experience["classification_report"]["Experienced"]["support"] == 31
    assert experience["classification_report"]["Experienced"]["recall"] == 0.0
    assert experience["classification_report"]["Fresher"]["recall"] == pytest.approx(0.1923, abs=0.0001)
    assert experience["classification_report"]["Intermediate"]["recall"] == 0.0
    assert len(experience["confusion_matrix"]) == 3

    role = report["job_role_without_role_name_sentence"]
    assert role["test_rows"] == 51
    assert role["classification_report"]["macro avg"]["precision"] == 1.0
    assert role["classification_report"]["macro avg"]["recall"] == 1.0
    assert len(role["confusion_matrix"]) == 5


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
    stress = report["synthetic_stress_tests"]
    assert "Synthetic stress tests only" in stress["evaluation_scope"]
    assert stress["experience_unseen_template"]["test_rows"] > 0
    assert stress["experience_unseen_template"]["classification_report"]["macro avg"]["recall"] < 1.0
    assert stress["job_role_without_role_name_sentence"]["classification_report"]["macro avg"]["precision"] > 0.0
    assert (model_dir / "evaluation.json").is_file()
    assert (model_dir / "job_role_model.pkl").is_file()
    assert (model_dir / "experience_model.pkl").is_file()


def test_private_skill_benchmark_outputs_aggregate_metrics_only(tmp_path):
    path = tmp_path / "private-skill-benchmark.csv"
    pd.DataFrame([{
        "case_id": "anon-001",
        "consent_confirmed": "yes",
        "resume_text": "Python and JavaScript developer",
        "job_description": "Requirements: Python and SQL. Nice to have: AWS.",
        "gold_resume_skills": "Python; JavaScript",
        "gold_required_jd_skills": "Python; SQL",
        "gold_preferred_jd_skills": "AWS",
    }]).to_csv(path, index=False)

    report = evaluate_benchmark(path)

    assert report["benchmark_cases"] == 1
    assert report["resume_skill_extraction"]["micro"]["f1"] == 1.0
    assert report["required_job_skills"]["micro"]["f1"] == 1.0
    assert report["preferred_job_skills"]["micro"]["f1"] == 1.0
    assert "Python and JavaScript developer" not in str(report)


def test_private_skill_benchmark_rejects_cases_without_consent(tmp_path):
    path = tmp_path / "private-skill-benchmark.csv"
    pd.DataFrame([{
        "case_id": "anon-001",
        "consent_confirmed": "no",
        "resume_text": "",
        "job_description": "",
        "gold_resume_skills": "",
        "gold_required_jd_skills": "",
        "gold_preferred_jd_skills": "",
    }]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="confirmed consent"):
        evaluate_benchmark(path)


def test_requirement_classification_reports_wrong_and_missing_categories():
    report = score_requirement_classification(
        [["Python"]],
        [["AWS"]],
        [["AWS"]],
        [[]],
    )

    assert report["adjudicated_skill_mentions"] == 2
    assert report["confusion_counts"] == {
        "required": {"required": 0, "preferred": 0, "not_extracted": 1},
        "preferred": {"required": 1, "preferred": 0, "not_extracted": 0},
    }
    assert report["macro"]["f1"] == 0.0


def test_synthetic_skill_suite_reports_scope_and_aggregate_metrics():
    report = evaluate_synthetic_cases()

    assert report["case_count"] == 32
    assert "synthetic" in report["evaluation_scope"].casefold()
    assert report["resume_skill_extraction"]["micro"]["f1"] == 1.0
    assert report["required_job_skills"]["micro"]["f1"] == 1.0
    assert report["preferred_job_skills"]["micro"]["f1"] == 1.0
    assert report["requirement_classification"]["macro"]["f1"] == 1.0
    assert report["requirement_classification"]["adjudicated_skill_mentions"] > 0


def test_synthetic_skill_suite_rejects_malformed_case_json(tmp_path):
    path = tmp_path / "malformed-cases.json"
    path.write_text('["not an object"]', encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        evaluate_synthetic_cases(path)
