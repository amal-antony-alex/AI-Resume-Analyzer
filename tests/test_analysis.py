from pathlib import Path

import pytest

from resume_analysis import (
    ModelArtifacts,
    ModelLoadError,
    build_skill_analysis_export,
    load_models,
    predict_resume,
    text_overlap_score,
)


def test_overlap_returns_zero_for_empty_or_nonword_content():
    assert text_overlap_score("", "Python developer") == 0.0
    assert text_overlap_score("!!!", "???") == 0.0


def test_overlap_is_bounded_and_identical_text_is_high():
    score = text_overlap_score("Python SQL developer", "Python SQL developer")
    assert 0.0 <= score <= 100.0
    assert score == pytest.approx(100.0)


def test_missing_model_files_raise_actionable_error(tmp_path: Path):
    with pytest.raises(ModelLoadError, match="Missing model files"):
        load_models(tmp_path)


def test_corrupt_model_files_raise_actionable_error(tmp_path: Path):
    for name in (
        "job_role_model.pkl", "job_role_vectorizer.pkl",
        "experience_model.pkl", "experience_vectorizer.pkl",
    ):
        (tmp_path / name).write_bytes(b"not a joblib model")
    with pytest.raises(ModelLoadError, match="could not be loaded"):
        load_models(tmp_path)


def test_loaded_demo_models_handle_out_of_vocabulary_text():
    models = load_models(Path("models"))
    result = predict_resume("qzxv plmokn unrelated vocabulary", models)
    assert result["role"] == "Insufficient vocabulary overlap"
    assert result["experience"] == "Insufficient vocabulary overlap"


def test_model_predictions_decline_text_outside_their_vocabulary():
    class EmptyVectorizer:
        def transform(self, texts):
            return type("EmptyMatrix", (), {"nnz": 0})()

    artifacts = ModelArtifacts(object(), EmptyVectorizer(), object(), EmptyVectorizer())
    prediction = predict_resume("unrelated words", artifacts)
    assert prediction["role"] == "Insufficient vocabulary overlap"
    assert prediction["experience"] == "Insufficient vocabulary overlap"


def test_skill_analysis_export_excludes_experimental_classifier_predictions():
    skill_result = {
        "matched_required": ["Python"],
        "missing_required": ["SQL"],
        "matched_required_alternatives": [
            {"options": ["JavaScript", "TypeScript"], "matched": ["TypeScript"]}
        ],
        "missing_required_alternatives": [],
        "matched_preferred": [],
        "missing_preferred": ["AWS"],
        "matched_preferred_alternatives": [],
        "missing_preferred_alternatives": [],
        "required_coverage": 50.0,
        "preferred_coverage": 0.0,
    }

    result = build_skill_analysis_export(
        ["Python"], text_overlap=42.0, skill_result=skill_result
    )

    assert result["resume_skills"] == ["Python"]
    assert result["text_overlap_indicator"] == 42.0
    assert result["required_alternatives_found"] == [
        "JavaScript or TypeScript (matched: TypeScript)"
    ]
    assert "predicted_role" not in result
    assert "predicted_experience" not in result
