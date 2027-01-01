"""Analysis and model-loading functions used by the Streamlit interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ModelLoadError(RuntimeError):
    """Raised when trained model artifacts are unavailable or incompatible."""


@dataclass(frozen=True)
class ModelArtifacts:
    role_model: object
    role_vectorizer: object
    experience_model: object
    experience_vectorizer: object


def load_models(model_dir: Path) -> ModelArtifacts:
    """Load the four trusted local model artifacts with an actionable error."""
    names = (
        "job_role_model.pkl", "job_role_vectorizer.pkl",
        "experience_model.pkl", "experience_vectorizer.pkl",
    )
    paths = [model_dir / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ModelLoadError("Missing model files: " + ", ".join(missing))
    try:
        loaded = [joblib.load(path) for path in paths]
    except Exception as exc:
        raise ModelLoadError(
            "Model files could not be loaded. Reinstall the pinned requirements "
            "or retrain them with `python -m training.train_models`."
        ) from exc
    return ModelArtifacts(*loaded)


def predict_resume(text: str, models: ModelArtifacts) -> dict[str, str]:
    """Predict demo role and experience labels from resume text."""
    if not text.strip():
        raise ValueError("Resume text must not be empty.")
    role_vector = models.role_vectorizer.transform([text])
    experience_vector = models.experience_vectorizer.transform([text])
    role = (
        str(models.role_model.predict(role_vector)[0])
        if role_vector.nnz
        else "Insufficient vocabulary overlap"
    )
    experience = (
        str(models.experience_model.predict(experience_vector)[0])
        if experience_vector.nnz
        else "Insufficient vocabulary overlap"
    )
    return {
        "role": role,
        "experience": experience,
    }


def text_overlap_score(resume_text: str, job_description: str) -> float:
    """Return TF-IDF wording overlap on a 0–100 scale, not a hiring score."""
    if not resume_text.strip() or not job_description.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        vectors = vectorizer.fit_transform([resume_text, job_description])
    except ValueError as exc:
        if "empty vocabulary" in str(exc).casefold():
            return 0.0
        raise
    return round(float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100), 2)


def build_skill_analysis_export(
    resume_skills: list[str],
    *,
    text_overlap: float | None = None,
    skill_result: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the CSV payload without including experimental classifier outputs."""
    result: dict[str, object] = {"resume_skills": resume_skills}
    if text_overlap is not None and skill_result is not None:
        result.update(
            text_overlap_indicator=text_overlap,
            required_skills_found=skill_result["matched_required"],
            required_skills_not_found=skill_result["missing_required"],
            required_alternatives_found=[
                f"{' or '.join(group['options'])} (matched: {', '.join(group['matched'])})"
                for group in skill_result.get("matched_required_alternatives", [])
            ],
            required_alternatives_not_found=[
                " or ".join(group)
                for group in skill_result.get("missing_required_alternatives", [])
            ],
            preferred_skills_found=skill_result["matched_preferred"],
            preferred_skills_not_found=skill_result["missing_preferred"],
            preferred_alternatives_found=[
                f"{' or '.join(group['options'])} (matched: {', '.join(group['matched'])})"
                for group in skill_result.get("matched_preferred_alternatives", [])
            ],
            preferred_alternatives_not_found=[
                " or ".join(group)
                for group in skill_result.get("missing_preferred_alternatives", [])
            ],
            required_skill_coverage=skill_result["required_coverage"],
            preferred_skill_coverage=skill_result["preferred_coverage"],
        )
    return result
