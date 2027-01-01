"""Evaluate skill extraction on a private, consented CSV benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

from skills import canonicalize_skills, extract_job_requirements, extract_skills

REQUIRED_COLUMNS = {
    "case_id",
    "consent_confirmed",
    "resume_text",
    "job_description",
    "gold_resume_skills",
    "gold_required_jd_skills",
    "gold_preferred_jd_skills",
}


def _parse_label_cell(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return canonicalize_skills([part.strip() for part in str(value).split(";") if part.strip()])


def score_skill_sets(gold_rows: list[list[str]], predicted_rows: list[list[str]]) -> dict[str, object]:
    labels = sorted(
        {label for row in gold_rows + predicted_rows for label in row},
        key=str.casefold,
    )
    if not labels:
        return {
            "cases_with_labels": 0,
            "evaluated_skill_labels": 0,
            "micro": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
        }
    encoder = MultiLabelBinarizer(classes=labels)
    gold_matrix = encoder.fit_transform(gold_rows)
    predicted_matrix = encoder.transform(predicted_rows)
    result: dict[str, object] = {
        "cases_with_labels": sum(bool(row) for row in gold_rows),
        "evaluated_skill_labels": len(labels),
    }
    for average in ("micro", "macro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold_matrix,
            predicted_matrix,
            average=average,
            zero_division=0,
        )
        result[average] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
        }
    return result


def score_requirement_classification(
    gold_required_rows: list[list[str]],
    gold_preferred_rows: list[list[str]],
    predicted_required_rows: list[list[str]],
    predicted_preferred_rows: list[list[str]],
) -> dict[str, object]:
    """Score required/preferred decisions on adjudicated skill mentions.

    Missing predictions are counted explicitly. Extra predicted skills remain
    covered by the required/preferred skill-set precision metrics.
    """
    if not (
        len(gold_required_rows)
        == len(gold_preferred_rows)
        == len(predicted_required_rows)
        == len(predicted_preferred_rows)
    ):
        raise ValueError("Requirement classification rows must have equal lengths")

    categories = ("required", "preferred")
    predicted_categories = (*categories, "not_extracted")
    confusion = {gold: {predicted: 0 for predicted in predicted_categories} for gold in categories}
    y_true: list[str] = []
    y_pred: list[str] = []

    for gold_required, gold_preferred, predicted_required, predicted_preferred in zip(
        gold_required_rows,
        gold_preferred_rows,
        predicted_required_rows,
        predicted_preferred_rows,
    ):
        gold_required_set = set(gold_required)
        gold_preferred_set = set(gold_preferred)
        if gold_required_set & gold_preferred_set:
            raise ValueError("A gold job skill cannot be both required and preferred")
        predicted_required_set = set(predicted_required)
        predicted_preferred_set = set(predicted_preferred)

        for skill, gold_category in [
            *((skill, "required") for skill in gold_required_set),
            *((skill, "preferred") for skill in gold_preferred_set),
        ]:
            if skill in predicted_required_set:
                predicted_category = "required"
            elif skill in predicted_preferred_set:
                predicted_category = "preferred"
            else:
                predicted_category = "not_extracted"
            confusion[gold_category][predicted_category] += 1
            y_true.append(gold_category)
            y_pred.append(predicted_category)

    if y_true:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(categories),
            average="macro",
            zero_division=0,
        )
        metrics = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
        }
    else:
        metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "adjudicated_skill_mentions": len(y_true),
        "confusion_counts": confusion,
        "macro": metrics,
    }


def evaluate_benchmark(csv_path: Path) -> dict[str, object]:
    """Return aggregate metrics only. Input text is never copied to the report."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {csv_path}")
    frame = pd.read_csv(csv_path, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Benchmark is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Benchmark contains no cases")
    consent = frame["consent_confirmed"].astype(str).str.casefold().isin({"true", "yes"})
    if not consent.all():
        raise ValueError("Every benchmark case must have confirmed consent")
    if frame["case_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Every benchmark case needs an anonymous case_id")
    if frame["case_id"].astype(str).duplicated().any():
        raise ValueError("Benchmark case_id values must be unique")

    gold_resume = [_parse_label_cell(row) for row in frame["gold_resume_skills"]]
    predicted_resume = [extract_skills(text) for text in frame["resume_text"]]
    gold_required = [_parse_label_cell(row) for row in frame["gold_required_jd_skills"]]
    gold_preferred = [_parse_label_cell(row) for row in frame["gold_preferred_jd_skills"]]
    predicted_required: list[list[str]] = []
    predicted_preferred: list[list[str]] = []
    for text in frame["job_description"]:
        requirements = extract_job_requirements(text)
        predicted_required.append(
            requirements.required
            + [skill for group in requirements.required_alternatives for skill in group]
        )
        predicted_preferred.append(
            requirements.preferred
            + [skill for group in requirements.preferred_alternatives for skill in group]
        )

    return {
        "benchmark_cases": len(frame),
        "privacy_scope": "Aggregate skill metrics only. No resume or job-description text is included.",
        "resume_skill_extraction": score_skill_sets(gold_resume, predicted_resume),
        "required_job_skills": score_skill_sets(gold_required, predicted_required),
        "preferred_job_skills": score_skill_sets(gold_preferred, predicted_preferred),
        "requirement_classification": score_requirement_classification(
            gold_required, gold_preferred, predicted_required, predicted_preferred
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Private consented benchmark CSV")
    parser.add_argument("--output", type=Path, help="Optional path for aggregate JSON metrics")
    args = parser.parse_args()
    report = evaluate_benchmark(args.csv_path)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
