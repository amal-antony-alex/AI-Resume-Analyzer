"""Shared skill vocabulary and resume/job-description comparison helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass


SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Adobe XD": ("Adobe XD",),
    "Android": ("Android",),
    "AWS": ("AWS", "Amazon Web Services"),
    "Azure": ("Azure", "Microsoft Azure"),
    "C++": ("C++", "CPP"),
    "C#": ("C#", "C Sharp"),
    "CSS": ("CSS",),
    "Data Analysis": ("Data Analysis", "Data Analytics"),
    "Data Science": ("Data Science",),
    "Deep Learning": ("Deep Learning",),
    "Django": ("Django",),
    "Docker": ("Docker",),
    "Figma": ("Figma",),
    "Flask": ("Flask",),
    "FastAPI": ("FastAPI",),
    "Git": ("Git",),
    "Google Cloud": ("Google Cloud", "GCP"),
    "HTML": ("HTML",),
    "Java": ("Java",),
    "JavaScript": ("JavaScript", "JS"),
    "Kotlin": ("Kotlin",),
    "Kubernetes": ("Kubernetes", "K8s"),
    "Machine Learning": ("Machine Learning", "ML"),
    "MySQL": ("MySQL", "My SQL"),
    "Node.js": ("Node.js", "Node JS", "NodeJS"),
    "NumPy": ("NumPy", "Numerical Python"),
    "Pandas": ("Pandas",),
    "PostgreSQL": ("PostgreSQL", "Postgres", "Postgre SQL"),
    "Python": ("Python", "Py"),
    "React": ("React", "React.js", "ReactJS", "React JS"),
    "REST API": ("REST API", "REST APIs", "RESTful API", "RESTful APIs"),
    "Scikit-learn": ("Scikit-learn", "Scikit learn", "Sklearn"),
    "SQL": ("SQL",),
    "Swift": ("Swift",),
    "SQLite": ("SQLite", "SQLite3"),
    "TensorFlow": ("TensorFlow",),
    "TypeScript": ("TypeScript", "TS"),
    "UI design": ("UI design", "User interface design"),
    "UX design": ("UX design", "User experience design"),
    "User research": ("User research",),
    "Usability testing": ("Usability testing",),
    "Wireframing": ("Wireframing",),
}


def _compile_skill_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    aliases: list[tuple[str, str]] = []
    for canonical, names in SKILL_ALIASES.items():
        aliases.extend((canonical, name) for name in names)
    aliases.sort(key=lambda item: len(item[1]), reverse=True)
    return tuple(
        (canonical, re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE))
        for canonical, alias in aliases
    )


_SKILL_PATTERNS = _compile_skill_patterns()
_ALIAS_TO_CANONICAL = {
    alias.casefold(): canonical
    for canonical, aliases in SKILL_ALIASES.items()
    for alias in aliases
}


@dataclass(frozen=True)
class SkillRequirements:
    required: list[str]
    preferred: list[str]


def canonicalize_skills(skills: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Return unique known skill names in stable display order."""
    canonical = {
        _ALIAS_TO_CANONICAL.get(skill.casefold(), skill.strip())
        for skill in skills
        if skill and skill.strip()
    }
    return sorted(canonical, key=str.casefold)


def extract_skills(text: str) -> list[str]:
    """Extract known skills using word-aware aliases."""
    found: set[str] = set()
    for canonical, pattern in _SKILL_PATTERNS:
        if pattern.search(text):
            found.add(canonical)
    return sorted(found, key=str.casefold)


def extract_skill_evidence(text: str) -> dict[str, str]:
    """Return a short source-text excerpt for each detected canonical skill."""
    evidence: dict[str, str] = {}
    for canonical, pattern in _SKILL_PATTERNS:
        match = pattern.search(text)
        if not match or canonical in evidence:
            continue
        starts = [text.rfind(mark, 0, match.start()) for mark in (".", "\n", ";")]
        start = max(starts) + 1
        ends = [position for mark in (".", "\n", ";") if (position := text.find(mark, match.end())) >= 0]
        end = min(ends) + 1 if ends else len(text)
        excerpt = " ".join(text[start:end].split())
        if len(excerpt) > 240:
            excerpt = excerpt[:237].rstrip() + "..."
        evidence[canonical] = excerpt
    return evidence


_PREFERRED_CONTEXT = re.compile(
    r"\b(preferred|preferable|nice to have|bonus|a plus|desired|advantageous|optional)\b",
    re.IGNORECASE,
)
_REQUIRED_CONTEXT = re.compile(
    r"\b(required|requirements|must|essential|minimum|you need|you have)\b",
    re.IGNORECASE,
)
_NOT_REQUIRED_CONTEXT = re.compile(
    r"\b(?:not\s+(?:a\s+)?(?:required|requirement|mandatory|needed)|"
    r"no\s+(?:requirement|need)\s+for)\b",
    re.IGNORECASE,
)


def extract_job_requirements(job_description: str) -> SkillRequirements:
    """Extract JD skills, treating clearly preferred skills separately.

    A skill defaults to required when the job description does not explicitly
    describe it as preferred. This keeps the coverage denominator visible and
    deterministic while avoiding invented skill requirements.
    """
    required: set[str] = set()
    preferred: set[str] = set()
    text = job_description or ""

    section_is_preferred = False
    chunks = re.split(r"(?<=[.!?])\s+|[;,]|\n+|\band\b", text, flags=re.IGNORECASE)
    for line in chunks:
        line_has_preferred = bool(_PREFERRED_CONTEXT.search(line))
        line_has_required = bool(_REQUIRED_CONTEXT.search(line))
        if line_has_preferred and not line_has_required:
            section_is_preferred = True
        elif line_has_required and not _PREFERRED_CONTEXT.search(line):
            section_is_preferred = False

        for canonical, pattern in _SKILL_PATTERNS:
            matches = list(pattern.finditer(line))
            if not matches:
                continue
            if _NOT_REQUIRED_CONTEXT.search(line):
                if line_has_preferred:
                    preferred.add(canonical)
                continue
            if line_has_required and not _PREFERRED_CONTEXT.search(line):
                required.add(canonical)
            elif line_has_preferred:
                preferred.add(canonical)
            elif section_is_preferred:
                preferred.add(canonical)
            else:
                required.add(canonical)

    # If a skill appears in both contexts, the explicit required mention wins.
    preferred -= required
    return SkillRequirements(
        required=sorted(required, key=str.casefold),
        preferred=sorted(preferred, key=str.casefold),
    )


def skill_gap_analysis(resume_skills: list[str], job_description: str) -> dict[str, object]:
    """Compare skills required or preferred by a job with extracted resume skills."""
    resume_set = set(canonicalize_skills(resume_skills))
    requirements = extract_job_requirements(job_description)
    required_set = set(requirements.required)
    preferred_set = set(requirements.preferred)
    matched_required = sorted(resume_set & required_set, key=str.casefold)
    missing_required = sorted(required_set - resume_set, key=str.casefold)
    matched_preferred = sorted(resume_set & preferred_set, key=str.casefold)
    missing_preferred = sorted(preferred_set - resume_set, key=str.casefold)
    coverage = (
        round(100 * len(matched_required) / len(required_set), 2)
        if required_set
        else None
    )
    preferred_coverage = (
        round(100 * len(matched_preferred) / len(preferred_set), 2)
        if preferred_set
        else None
    )
    return {
        "resume_skills": canonicalize_skills(resume_skills),
        "required_skills": requirements.required,
        "preferred_skills": requirements.preferred,
        "matched_required": matched_required,
        "missing_required": missing_required,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "required_coverage": coverage,
        "preferred_coverage": preferred_coverage,
    }
