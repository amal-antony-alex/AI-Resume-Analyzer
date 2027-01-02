import pytest

from skills import (
    SKILL_ALIASES,
    extract_job_requirements,
    extract_skills,
    skill_gap_analysis,
)

SKILL_ALIAS_CASES = [
    (canonical, alias)
    for canonical, aliases in SKILL_ALIASES.items()
    for alias in aliases
]


@pytest.mark.parametrize(("canonical", "alias"), SKILL_ALIAS_CASES)
def test_each_configured_alias_matches_with_case_and_punctuation(canonical, alias):
    assert extract_skills(f"Experience: {alias.lower()}!") == [canonical]


@pytest.mark.parametrize(("canonical", "alias"), SKILL_ALIAS_CASES)
def test_each_configured_alias_respects_embedded_word_boundaries(canonical, alias):
    assert extract_skills(f"x{alias}y") == []


def test_skill_extraction_handles_aliases_and_word_boundaries():
    assert extract_skills("JavaScript, JS, Java, SQL and SQLAlchemy") == [
        "Java", "JavaScript", "SQL"
    ]


def test_skill_extraction_handles_common_technology_variants_without_substring_hits():
    assert extract_skills(
        "Built React JS apps. Used PostgreSQL, SQLite3, and RESTful APIs. JavaScript only."
    ) == ["JavaScript", "PostgreSQL", "React", "REST API", "SQLite"]


def test_skill_aliases_do_not_report_contained_technology_names_separately():
    assert extract_skills("React JS, My SQL, and Node.js") == ["MySQL", "Node.js", "React"]


def test_python_short_alias_does_not_match_source_file_extensions():
    assert extract_skills("Created app.py and MAIN.PY, then shared the files.") == []
    assert extract_skills("Py developer with a Python project") == ["Python"]


def test_google_cloud_platform_alias_is_canonicalized():
    assert extract_skills("Deployed a service on Google Cloud Platform") == ["Google Cloud"]


def test_skill_gap_compares_resume_against_job_requirements():
    result = skill_gap_analysis(
        ["Python", "JS"],
        "Required: Python and JavaScript. Nice to have: AWS.",
    )
    assert result["required_skills"] == ["JavaScript", "Python"]
    assert result["matched_required"] == ["JavaScript", "Python"]
    assert result["missing_required"] == []
    assert result["preferred_skills"] == ["AWS"]
    assert result["missing_preferred"] == ["AWS"]
    assert result["required_coverage"] == 100.0
    assert result["preferred_coverage"] == 0.0


def test_missing_required_skill_uses_job_description_denominator():
    result = skill_gap_analysis(["Python"], "Python, SQL, and React are required.")
    assert result["matched_required"] == ["Python"]
    assert result["missing_required"] == ["React", "SQL"]
    assert result["required_coverage"] == 33.33


def test_explicit_or_alternatives_count_as_one_requirement_unit():
    result = skill_gap_analysis(
        ["TypeScript"],
        "JavaScript or TypeScript is required.",
    )
    assert result["required_skills"] == []
    assert result["required_alternatives"] == [["JavaScript", "TypeScript"]]
    assert result["matched_required_alternatives"] == [
        {"options": ["JavaScript", "TypeScript"], "matched": ["TypeScript"]}
    ]
    assert result["missing_required_alternatives"] == []
    assert result["required_coverage"] == 100.0


def test_unmatched_or_alternatives_are_one_missing_requirement():
    result = skill_gap_analysis([], "JavaScript or TypeScript is required.")
    assert result["missing_required_alternatives"] == [["JavaScript", "TypeScript"]]
    assert result["required_coverage"] == 0.0


def test_preferred_or_alternatives_use_the_preferred_coverage_group():
    result = skill_gap_analysis(["JavaScript"], "Python or JavaScript is a plus.")
    assert result["preferred_alternatives"] == [["JavaScript", "Python"]]
    assert result["preferred_coverage"] == 100.0


def test_chained_or_alternatives_form_one_requirement_group():
    result = skill_gap_analysis(
        ["Kotlin"],
        "JavaScript or TypeScript or Kotlin is required.",
    )
    assert result["required_alternatives"] == [["JavaScript", "Kotlin", "TypeScript"]]
    assert result["required_coverage"] == 100.0


def test_required_options_are_removed_from_overlapping_preferred_alternatives():
    requirements = extract_job_requirements(
        "Python or JavaScript is required. JavaScript or TypeScript is preferred."
    )
    assert requirements.required_alternatives == [["JavaScript", "Python"]]
    assert requirements.preferred == ["TypeScript"]
    assert requirements.preferred_alternatives == []


def test_comma_list_with_final_or_is_one_alternative_group():
    requirements = extract_job_requirements(
        "One of Python, JavaScript, or Java is required."
    )
    assert requirements.required == []
    assert requirements.required_alternatives == [["Java", "JavaScript", "Python"]]


def test_comma_separated_following_skill_stays_independent_of_or_group():
    requirements = extract_job_requirements("Python or JavaScript, SQL are required.")
    assert requirements.required == ["SQL"]
    assert requirements.required_alternatives == [["JavaScript", "Python"]]


def test_empty_job_description_has_no_coverage_score():
    result = skill_gap_analysis(["Python"], "")
    assert result["required_skills"] == []
    assert result["preferred_skills"] == []
    assert result["required_coverage"] is None


def test_preferred_skill_classification_and_required_precedence():
    requirements = extract_job_requirements(
        "Python is required. Python is a plus. Preferred: AWS."
    )
    assert requirements.required == ["Python"]
    assert requirements.preferred == ["AWS"]


def test_preferred_section_applies_to_following_lines():
    requirements = extract_job_requirements(
        "Required skills:\nPython\nNice to have:\nAWS\nKubernetes"
    )
    assert requirements.required == ["Python"]
    assert requirements.preferred == ["AWS", "Kubernetes"]


def test_inline_preference_does_not_change_markdown_section():
    requirements = extract_job_requirements(
        "## Required skills\n"
        "- Relational database familiarity, preferably PostgreSQL.\n"
        "- React and/or Nest.js experience.\n"
        "## Nice-to-have qualifications\n"
        "- AWS and Terraform.\n"
        "## Other qualifications\n"
        "- Python."
    )
    assert requirements.required == ["Python"]
    assert requirements.required_alternatives == [["NestJS", "React"]]
    assert requirements.preferred == ["AWS", "PostgreSQL", "Terraform"]


def test_required_and_preferred_mentions_in_one_sentence_are_separated():
    requirements = extract_job_requirements("Python is required and AWS is preferred.")
    assert requirements.required == ["Python"]
    assert requirements.preferred == ["AWS"]


def test_contrast_words_separate_required_and_preferred_skills():
    requirements = extract_job_requirements(
        "Python is required but AWS is preferred, while Azure is optional."
    )
    assert requirements.required == ["Python"]
    assert requirements.preferred == ["AWS", "Azure"]


def test_explicitly_not_required_skills_are_not_reported_as_required():
    requirements = extract_job_requirements(
        "Python is not required. No requirement for AWS. Java is required."
    )
    assert requirements.required == ["Java"]
    assert requirements.preferred == []


def test_not_required_but_preferred_skill_is_reported_as_preferred():
    requirements = extract_job_requirements("Python is not required but preferred.")
    assert requirements.required == []
    assert requirements.preferred == ["Python"]


def test_shared_negation_applies_to_all_skills_in_a_conjunction():
    requirements = extract_job_requirements("AWS and Azure are not mandatory.")
    assert requirements.required == []
    assert requirements.preferred == []


def test_desirable_marks_a_skill_as_preferred():
    requirements = extract_job_requirements("FastAPI is desirable.")
    assert requirements.required == []
    assert requirements.preferred == ["FastAPI"]


@pytest.mark.parametrize(
    "job_description",
    [
        "Knowledge of Python would be helpful.",
        "Java experience is beneficial.",
        "AWS proficiency would be an advantage.",
        "Figma would help in this role.",
        "TypeScript would be useful.",
    ],
)
def test_helpful_and_beneficial_wording_marks_skills_as_preferred(job_description):
    requirements = extract_job_requirements(job_description)
    assert requirements.required == []
    assert requirements.preferred
    assert len(requirements.preferred) == 1


def test_explicit_required_cue_wins_over_soft_preference_cue():
    requirements = extract_job_requirements(
        "Python is helpful but required. Java is beneficial and essential."
    )
    assert requirements.required == ["Java", "Python"]
    assert requirements.preferred == []


def test_negated_required_skill_can_still_be_classified_as_preferred():
    requirements = extract_job_requirements("Python is helpful but not required.")
    assert requirements.required == []
    assert requirements.preferred == ["Python"]


def test_trailing_preference_cue_applies_to_a_comma_and_conjunction_skill_list():
    requirements = extract_job_requirements(
        "Python, Java, and AWS are helpful but not required."
    )
    assert requirements.required == []
    assert requirements.preferred == ["AWS", "Java", "Python"]


def test_trailing_required_cue_applies_to_a_comma_and_conjunction_skill_list():
    requirements = extract_job_requirements("Python, Java, and AWS are required.")
    assert requirements.required == ["AWS", "Java", "Python"]
    assert requirements.preferred == []


def test_common_negated_requirement_phrases_are_excluded():
    requirements = extract_job_requirements(
        "Python isn't required. Java is not a must. No need for AWS."
    )
    assert requirements.required == []
    assert requirements.preferred == []


def test_no_need_and_not_strict_requirement_phrases_are_excluded():
    requirements = extract_job_requirements(
        "No need to know Python. No need to use AWS. Java is not a strict requirement."
    )
    assert requirements.required == []
    assert requirements.preferred == []


def test_negated_experience_and_prerequisite_wording_is_not_required():
    requirements = extract_job_requirements(
        "No Python experience required. No prior experience with Java needed. "
        "Neither AWS nor Azure is required. C++ is not a prerequisite."
    )
    assert requirements.required == []
    assert requirements.preferred == []


def test_negative_experience_clause_does_not_hide_a_positive_requirement():
    requirements = extract_job_requirements(
        "No Python experience required, but Java is required."
    )
    assert requirements.required == ["Java"]
    assert requirements.preferred == []


def test_hyphenated_nice_to_have_marks_preferred_skills():
    requirements = extract_job_requirements("FastAPI is nice-to-have.")
    assert requirements.required == []
    assert requirements.preferred == ["FastAPI"]
