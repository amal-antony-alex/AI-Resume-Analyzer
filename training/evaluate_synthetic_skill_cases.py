"""Score the repository's hand-authored synthetic skill-analysis cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from skills import canonicalize_skills, extract_job_requirements, extract_skills
from training.evaluate_skill_benchmark import (
    score_requirement_classification,
    score_skill_sets,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = PROJECT_DIR / "data" / "synthetic_skill_cases.json"
LABEL_FIELDS = (
    "gold_resume_skills",
    "gold_required_jd_skills",
    "gold_preferred_jd_skills",
)


def evaluate_synthetic_cases(cases_path: Path = DEFAULT_CASES_PATH) -> dict[str, object]:
    """Return aggregate-only metrics for checked-in synthetic test cases."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Synthetic skill cases must be a non-empty JSON list")
    if not all(isinstance(case, dict) for case in cases):
        raise ValueError("Every synthetic skill case must be a JSON object")
    case_ids = [str(case.get("case_id", "")).strip() for case in cases]
    if any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        raise ValueError("Every synthetic case needs a unique case_id")

    gold_resume: list[list[str]] = []
    predicted_resume: list[list[str]] = []
    gold_required: list[list[str]] = []
    predicted_required: list[list[str]] = []
    gold_preferred: list[list[str]] = []
    predicted_preferred: list[list[str]] = []
    for case in cases:
        if not isinstance(case, dict) or not {"resume_text", "job_description", *LABEL_FIELDS} <= set(case):
            raise ValueError("Every synthetic case must include resume, job description, and gold labels")
        if not isinstance(case["resume_text"], str) or not isinstance(case["job_description"], str):
            raise TypeError("Synthetic resume text and job descriptions must be strings")
        if any(
            not isinstance(case[field], list)
            or not all(isinstance(label, str) for label in case[field])
            for field in LABEL_FIELDS
        ):
            raise ValueError("Synthetic gold skill labels must be lists of strings")
        gold_resume.append(canonicalize_skills(case["gold_resume_skills"]))
        predicted_resume.append(extract_skills(case["resume_text"]))
        requirements = extract_job_requirements(case["job_description"])
        gold_required.append(canonicalize_skills(case["gold_required_jd_skills"]))
        predicted_required.append(
            requirements.required
            + [skill for group in requirements.required_alternatives for skill in group]
        )
        gold_preferred.append(canonicalize_skills(case["gold_preferred_jd_skills"]))
        predicted_preferred.append(
            requirements.preferred
            + [skill for group in requirements.preferred_alternatives for skill in group]
        )

    return {
        "evaluation_scope": "Hand-authored synthetic regression cases only. Not a real-document accuracy estimate.",
        "case_count": len(cases),
        "resume_skill_extraction": score_skill_sets(gold_resume, predicted_resume),
        "required_job_skills": score_skill_sets(gold_required, predicted_required),
        "preferred_job_skills": score_skill_sets(gold_preferred, predicted_preferred),
        "requirement_classification": score_requirement_classification(
            gold_required, gold_preferred, predicted_required, predicted_preferred
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases_path", nargs="?", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON report path")
    args = parser.parse_args()
    report = evaluate_synthetic_cases(args.cases_path)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
