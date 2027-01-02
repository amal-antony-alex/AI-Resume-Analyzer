"""Shared skill vocabulary and resume/job-description comparison helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import pairwise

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
    "Google Cloud": ("Google Cloud", "Google Cloud Platform", "GCP"),
    "HTML": ("HTML",),
    "Java": ("Java",),
    "JavaScript": ("JavaScript", "JS"),
    "Jest": ("Jest", "Jest.js"),
    "Kotlin": ("Kotlin",),
    "Kubernetes": ("Kubernetes", "K8s"),
    "Machine Learning": ("Machine Learning", "ML"),
    "MongoDB": ("MongoDB", "Mongo DB"),
    "MySQL": ("MySQL", "My SQL"),
    "NestJS": ("NestJS", "Nest.js"),
    "Node.js": ("Node.js", "Node JS", "NodeJS"),
    "NumPy": ("NumPy", "Numerical Python"),
    "Pandas": ("Pandas",),
    "Playwright": ("Playwright",),
    "PostgreSQL": ("PostgreSQL", "Postgres", "Postgre SQL"),
    "Python": ("Python", "Py"),
    "React": ("React", "React.js", "ReactJS", "React JS"),
    "REST API": ("REST API", "REST APIs", "RESTful API", "RESTful APIs"),
    "Scikit-learn": ("Scikit-learn", "Scikit learn", "Sklearn"),
    "SQL": ("SQL",),
    "Swift": ("Swift",),
    "SQLite": ("SQLite", "SQLite3"),
    "TensorFlow": ("TensorFlow",),
    "Terraform": ("Terraform",),
    "TypeScript": ("TypeScript", "TS"),
    "UI design": ("UI design", "User interface design"),
    "UX design": ("UX design", "User experience design"),
    "User research": ("User research",),
    "Usability testing": ("Usability testing",),
    "Vitest": ("Vitest",),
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
    required_alternatives: list[list[str]] = field(default_factory=list)
    preferred_alternatives: list[list[str]] = field(default_factory=list)


def canonicalize_skills(skills: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Return unique known skill names in stable display order."""
    canonical = {
        _ALIAS_TO_CANONICAL.get(skill.casefold(), skill.strip())
        for skill in skills
        if skill and skill.strip()
    }
    return sorted(canonical, key=str.casefold)


def _find_skill_matches(text: str) -> list[tuple[str, re.Match[str]]]:
    """Find longest skill mentions first and discard aliases nested inside them."""
    accepted: list[tuple[str, re.Match[str]]] = []
    for canonical, pattern in _SKILL_PATTERNS:
        for match in pattern.finditer(text):
            if (
                canonical == "Python"
                and match.group().casefold() == "py"
                and match.start() > 0
                and text[match.start() - 1] == "."
            ):
                # Avoid treating source-file extensions such as ``app.py`` as skills.
                continue
            if any(
                outer.start() <= match.start() and match.end() <= outer.end()
                for _, outer in accepted
            ):
                continue
            accepted.append((canonical, match))
    return sorted(accepted, key=lambda item: item[1].start())


def _split_requirement_clauses(sentence: str) -> list[str]:
    """Split contrasting skill clauses while retaining trailing preference cues."""
    parts = re.split(r"\b(and(?!\s*/\s*or\b)|but|while|whereas)\b", sentence, flags=re.IGNORECASE)
    clauses = [parts[0]]
    for connector, following in zip(parts[1::2], parts[2::2]):
        if connector.casefold() == "but" and not _find_skill_matches(following):
            clauses[-1] = f"{clauses[-1]} but {following}"
        else:
            clauses.append(following)
    return clauses


def _find_or_group_details(text: str) -> list[tuple[int, int, list[str]]]:
    """Return spans and skill names for alternatives joined by ``or``."""
    matches = _find_skill_matches(text)
    if len(matches) < 2:
        return []

    connectors: list[str | None] = []
    for (_, previous), (_, following) in pairwise(matches):
        separator = text[previous.end():following.start()]
        if re.fullmatch(r"\s*,\s*or\s*", separator, re.IGNORECASE):
            connectors.append("comma_or")
        elif re.fullmatch(r"\s*(?:and\s*/\s*)?or\s*", separator, re.IGNORECASE):
            connectors.append("or")
        elif re.fullmatch(r"\s*,\s*", separator):
            connectors.append("comma")
        else:
            connectors.append(None)

    ranges: list[tuple[int, int]] = []
    for connector_index, connector in enumerate(connectors):
        if connector not in {"or", "comma_or"}:
            continue
        start = connector_index
        while start > 0 and connectors[start - 1] == "comma":
            if start > 1 and connectors[start - 2] in {"or", "comma_or"}:
                break
            start -= 1
        end = connector_index + 1

        merged: list[tuple[int, int]] = []
        for existing_start, existing_end in ranges:
            if existing_end >= start and end >= existing_start:
                start = min(start, existing_start)
                end = max(end, existing_end)
            else:
                merged.append((existing_start, existing_end))
        merged.append((start, end))
        ranges = merged

    groups: list[tuple[int, int, list[str]]] = []
    for start, end in sorted(ranges):
        group = list(dict.fromkeys(canonical for canonical, _ in matches[start : end + 1]))
        if len(group) > 1:
            groups.append((matches[start][1].start(), matches[end][1].end(), group))
    return groups


def _find_or_groups(text: str) -> list[list[str]]:
    """Find skill groups joined by ``or``, including comma-separated options."""
    return [group for _, _, group in _find_or_group_details(text)]


def _split_requirement_commas(sentence: str) -> list[str]:
    """Split comma clauses while preserving commas inside explicit or-groups."""
    group_spans = [
        (start, end) for start, end, _ in _find_or_group_details(sentence)
    ]
    clauses: list[str] = []
    start = 0
    for index, character in enumerate(sentence):
        if character == "," and not any(left <= index < right for left, right in group_spans):
            clauses.append(sentence[start:index])
            start = index + 1
    clauses.append(sentence[start:])
    return clauses


def extract_skills(text: str) -> list[str]:
    """Extract known skills using word-aware aliases."""
    found = {canonical for canonical, _ in _find_skill_matches(text)}
    return sorted(found, key=str.casefold)


def extract_skill_evidence(text: str) -> dict[str, str]:
    """Return a short source-text excerpt for each detected canonical skill."""
    evidence: dict[str, str] = {}
    for canonical, match in _find_skill_matches(text):
        if canonical in evidence:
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
    r"\b(preferred|preferable|preferably|nice(?:\s*-\s*|\s+)to(?:\s*-\s*|\s+)have|"
    r"bonus|a plus|desired|desirable|advantageous|advantage|helpful|beneficial|"
    r"useful|would\s+help|optional)\b",
    re.IGNORECASE,
)
_REQUIRED_CONTEXT = re.compile(
    r"\b(required|requirements|must|essential|minimum|you need|you have)\b",
    re.IGNORECASE,
)
_NOT_REQUIRED_CONTEXT = re.compile(
    r"\b(?:not\s+(?:a\s+)?(?:(?:strict|hard|formal)\s+)?"
    r"(?:required|requirement|mandatory|needed|necessary|prerequisite|must)|"
    r"(?:isn't|aren't|wasn't|weren't)\s+(?:a\s+)?"
    r"(?:required|requirement|mandatory|needed|necessary|prerequisite|must)|"
    r"(?:doesn't|don't|does\s+not|do\s+not)\s+require|"
    r"no\s+(?:requirement|need)\s+(?:for|to\s+(?:know|use|have))|"
    r"no\b[^.!?;\n]*\b(?:required|needed|necessary|prerequisite)|"
    r"neither\b[^.!?;\n]*\bnor\b[^.!?;\n]*"
    r"\b(?:required|mandatory|needed|necessary|prerequisite|must)|"
    r"unnecessary)\b",
    re.IGNORECASE,
)


def extract_job_requirements(job_description: str) -> SkillRequirements:
    """Extract direct and alternative JD skills, keeping preferred skills separate.

    A skill defaults to required when the job description does not explicitly
    describe it as preferred. This keeps the coverage denominator visible and
    deterministic while avoiding invented skill requirements. Skill groups
    joined directly by "or" count as one alternative requirement.
    """
    required: set[str] = set()
    preferred: set[str] = set()
    required_alternatives: set[tuple[str, ...]] = set()
    preferred_alternatives: set[tuple[str, ...]] = set()
    text = job_description or ""

    section_is_preferred = False
    sentences = re.split(r"(?<=[.!?])\s+|;|\n+", text, flags=re.IGNORECASE)
    for sentence in sentences:
        if re.match(r"^\s*#{1,6}\s+", sentence):
            section_is_preferred = bool(_PREFERRED_CONTEXT.search(sentence))
            continue
        heading = sentence.strip()
        if _PREFERRED_CONTEXT.match(heading):
            section_is_preferred = True
        elif _REQUIRED_CONTEXT.match(heading):
            section_is_preferred = False
        clauses = [
            clause
            for comma_clause in _split_requirement_commas(sentence)
            for clause in _split_requirement_clauses(comma_clause)
        ]
        for index, line in enumerate(clauses):
            line_has_preferred = bool(_PREFERRED_CONTEXT.search(line))
            line_has_required = bool(_REQUIRED_CONTEXT.search(line))
            line_not_required = bool(_NOT_REQUIRED_CONTEXT.search(line))
            if index + 1 < len(clauses) and not line_has_required:
                for following in clauses[index + 1 :]:
                    following_preferred = bool(_PREFERRED_CONTEXT.search(following))
                    following_not_required = bool(_NOT_REQUIRED_CONTEXT.search(following))
                    following_required = bool(_REQUIRED_CONTEXT.search(following))
                    if following_preferred or following_not_required or following_required:
                        line_has_preferred |= following_preferred
                        line_not_required |= following_not_required
                        line_has_required |= following_required
                        break

            alternative_groups = _find_or_groups(line)
            alternative_members = {skill for group in alternative_groups for skill in group}
            for canonical, _ in _find_skill_matches(line):
                if canonical in alternative_members:
                    continue
                if line_not_required:
                    if line_has_preferred:
                        preferred.add(canonical)
                    continue
                if line_has_required:
                    required.add(canonical)
                elif line_has_preferred or section_is_preferred:
                    preferred.add(canonical)
                else:
                    required.add(canonical)

            if line_not_required:
                if line_has_preferred:
                    preferred_alternatives.update(tuple(group) for group in alternative_groups)
                continue
            if line_has_required:
                required_alternatives.update(tuple(group) for group in alternative_groups)
            elif line_has_preferred or section_is_preferred:
                preferred_alternatives.update(tuple(group) for group in alternative_groups)
            else:
                required_alternatives.update(tuple(group) for group in alternative_groups)

    # If a skill appears in both contexts, the explicit required mention wins.
    preferred -= required
    required_alternative_members = {
        skill for group in required_alternatives for skill in group
    }
    required_alternatives = {
        group for group in required_alternatives if not (set(group) & required)
    }
    normalized_preferred_alternatives: set[tuple[str, ...]] = set()
    for group in preferred_alternatives:
        if set(group) & required:
            continue
        remaining_options = tuple(
            skill for skill in group if skill not in required_alternative_members
        )
        if len(remaining_options) == 1:
            preferred.add(remaining_options[0])
        elif len(remaining_options) > 1:
            normalized_preferred_alternatives.add(remaining_options)
    preferred_alternatives = normalized_preferred_alternatives
    required_alternative_members = {
        skill for group in required_alternatives for skill in group
    }
    preferred -= required_alternative_members
    return SkillRequirements(
        required=sorted(required, key=str.casefold),
        preferred=sorted(preferred, key=str.casefold),
        required_alternatives=sorted(
            (sorted(group, key=str.casefold) for group in required_alternatives),
            key=lambda group: tuple(skill.casefold() for skill in group),
        ),
        preferred_alternatives=sorted(
            (sorted(group, key=str.casefold) for group in preferred_alternatives),
            key=lambda group: tuple(skill.casefold() for skill in group),
        ),
    )


def skill_gap_analysis(resume_skills: list[str], job_description: str) -> dict[str, object]:
    """Compare direct and alternative job requirements with resume skills."""
    resume_set = set(canonicalize_skills(resume_skills))
    requirements = extract_job_requirements(job_description)
    required_set = set(requirements.required)
    preferred_set = set(requirements.preferred)
    matched_required = sorted(resume_set & required_set, key=str.casefold)
    missing_required = sorted(required_set - resume_set, key=str.casefold)
    matched_preferred = sorted(resume_set & preferred_set, key=str.casefold)
    missing_preferred = sorted(preferred_set - resume_set, key=str.casefold)
    matched_required_alternatives = [
        {"options": group, "matched": sorted(resume_set & set(group), key=str.casefold)}
        for group in requirements.required_alternatives
        if resume_set & set(group)
    ]
    missing_required_alternatives = [
        group for group in requirements.required_alternatives if not (resume_set & set(group))
    ]
    matched_preferred_alternatives = [
        {"options": group, "matched": sorted(resume_set & set(group), key=str.casefold)}
        for group in requirements.preferred_alternatives
        if resume_set & set(group)
    ]
    missing_preferred_alternatives = [
        group for group in requirements.preferred_alternatives if not (resume_set & set(group))
    ]
    required_units = len(required_set) + len(requirements.required_alternatives)
    preferred_units = len(preferred_set) + len(requirements.preferred_alternatives)
    matched_required_units = len(matched_required) + len(matched_required_alternatives)
    matched_preferred_units = len(matched_preferred) + len(matched_preferred_alternatives)
    coverage = (
        round(100 * matched_required_units / required_units, 2)
        if required_units
        else None
    )
    preferred_coverage = (
        round(100 * matched_preferred_units / preferred_units, 2)
        if preferred_units
        else None
    )
    return {
        "resume_skills": canonicalize_skills(resume_skills),
        "required_skills": requirements.required,
        "preferred_skills": requirements.preferred,
        "required_alternatives": requirements.required_alternatives,
        "preferred_alternatives": requirements.preferred_alternatives,
        "matched_required": matched_required,
        "missing_required": missing_required,
        "matched_required_alternatives": matched_required_alternatives,
        "missing_required_alternatives": missing_required_alternatives,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "matched_preferred_alternatives": matched_preferred_alternatives,
        "missing_preferred_alternatives": missing_preferred_alternatives,
        "required_coverage": coverage,
        "preferred_coverage": preferred_coverage,
    }
