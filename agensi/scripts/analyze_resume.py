from __future__ import annotations


# From skills.py
"""Shared skill vocabulary and resume/job-description comparison helpers."""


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


# From resume_parser.py
"""PDF extraction and conservative resume detail parsing."""


import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


MAX_PDF_PAGES = 20
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_TEXT_BYTES = 1 * 1024 * 1024
PDF_EXTRACTION_TIMEOUT_SECONDS = 10
_WORKER_ENVIRONMENT_KEYS = {
    "LANG",
    "LC_ALL",
    "PATH",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "WINDIR",
}
NOT_FOUND = "Not confidently identified"
_EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
_NAME_PATTERN = re.compile(
    r"^[^\W\d_](?:[^\W\d_]|[.'’\-])*(?:\s+[^\W\d_](?:[^\W\d_]|[.'’\-])*){1,4}$"
)
_NON_NAME_HEADINGS = {
    "resume", "curriculum vitae", "cv", "professional profile", "profile",
    "summary", "objective", "experience", "work experience", "education",
    "skills", "projects", "contact", "portfolio", "about me",
}
_ROLE_WORDS = {
    "administrator", "analyst", "architect", "consultant", "developer",
    "designer", "director", "engineer", "intern", "lead", "manager",
    "professor", "recruiter", "researcher", "scientist", "specialist", "student",
}


@dataclass(frozen=True)
class ResumeData:
    text: str
    name: str
    email: str
    skills: list[str]
    skill_evidence: dict[str, str]


class PDFExtractionError(RuntimeError):
    """Raised when PDF extraction fails or its input is rejected."""


class PDFExtractionTimeoutError(PDFExtractionError):
    """Raised when the isolated PDF parser exceeds its time limit."""


def _read_bounded(source: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while total <= MAX_PDF_BYTES:
        chunk = source.read(min(64 * 1024, MAX_PDF_BYTES + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > MAX_PDF_BYTES:
        raise PDFExtractionError("PDF exceeds the 10 MB processing limit.")
    return b"".join(chunks)


def _worker_environment() -> dict[str, str]:
    """Keep parser startup variables while excluding app secrets and Python overrides."""
    return {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _WORKER_ENVIRONMENT_KEYS
    }


def extract_resume_text(source: str | BinaryIO) -> str:
    """Extract PDF text in a child process with strict size and time limits."""
    if isinstance(source, str):
        with open(source, "rb") as pdf_file:
            pdf_bytes = _read_bounded(pdf_file)
    else:
        pdf_bytes = _read_bounded(source)

    worker_directory = Path(__file__).resolve().parent
    try:
        completed = subprocess.run(
            [sys.executable, __file__, "--pdf-worker"],
            input=pdf_bytes,
            capture_output=True,
            cwd=worker_directory,
            env=_worker_environment(),
            timeout=PDF_EXTRACTION_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PDFExtractionTimeoutError(
            f"PDF extraction exceeded the {PDF_EXTRACTION_TIMEOUT_SECONDS}-second time limit."
        ) from exc
    except OSError as exc:
        raise PDFExtractionError("The isolated PDF parser could not be started.") from exc

    if completed.returncode != 0:
        if completed.returncode == 3:
            raise PDFExtractionError(
                "Extracted PDF text exceeds the 1 MB processing limit."
            )
        raise PDFExtractionError("The PDF is damaged, password-protected, or unsupported.")
    try:
        return completed.stdout.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise PDFExtractionError("The PDF parser returned invalid text output.") from exc


def _find_name(text: str) -> str:
    for line in (
        unicodedata.normalize("NFC", line.strip())
        for line in text.splitlines()
        if line.strip()
    ):
        if len(line) > 80 or "@" in line or "http" in line.casefold():
            continue
        if line.casefold().strip(" :-") in _NON_NAME_HEADINGS:
            continue
        if _NAME_PATTERN.fullmatch(line) and not (_ROLE_WORDS & set(re.findall(r"[A-Za-z]+", line.casefold()))):
            return line
    return NOT_FOUND


def parse_resume_text(text: str) -> ResumeData:
    """Parse a text string extracted from a resume PDF."""
    normalized_text = (text or "").strip()
    email_match = _EMAIL_PATTERN.search(normalized_text)
    return ResumeData(
        text=normalized_text,
        name=_find_name(normalized_text) if normalized_text else NOT_FOUND,
        email=email_match.group(0) if email_match else NOT_FOUND,
        skills=extract_skills(normalized_text),
        skill_evidence=extract_skill_evidence(normalized_text),
    )


def parse_resume(source: str | BinaryIO) -> ResumeData:
    """Extract PDF text once and parse all available details from that text."""
    return parse_resume_text(extract_resume_text(source))


# From resume_parser_worker.py
"""Isolated child process used to parse one PDF from standard input."""


import sys
from io import BytesIO

from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams



class _OutputLimitExceeded(Exception):
    """Raised when parsed text exceeds the worker's bounded output size."""


class _BoundedBytesIO(BytesIO):
    """Collect parser output while enforcing a strict byte limit."""

    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_EXTRACTED_TEXT_BYTES:
            raise _OutputLimitExceeded
        return super().write(data)


def pdf_worker_main() -> int:
    pdf_bytes = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        print("PDF exceeds the 10 MB processing limit.", file=sys.stderr)
        return 2
    try:
        output = _BoundedBytesIO()
        extract_text_to_fp(
            BytesIO(pdf_bytes), output, laparams=LAParams(), maxpages=MAX_PDF_PAGES
        )
        text = output.getvalue().strip()
    except _OutputLimitExceeded:
        print("Extracted PDF text exceeds the 1 MB processing limit.", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - PDF libraries may raise varied malformed-input errors.
        print(type(exc).__name__, file=sys.stderr)
        return 2
    sys.stdout.buffer.write(text)
    return 0


# From resume_analysis.py
"""Analysis and model-loading functions used by the Streamlit interface."""



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity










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


# From analyze_resume.py
"""Compare a local text-based resume PDF with a UTF-8 job description."""

import argparse
import json
from pathlib import Path



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resume", type=Path)
    parser.add_argument("job_description", type=Path)
    args = parser.parse_args()
    try:
        with args.job_description.open(encoding="utf-8-sig") as source:
            description = source.read(100_001)
        if not description.strip() or len(description) > 100_000:
            parser.error("Provide a job description of 1 to 100,000 characters.")
        resume = parse_resume(str(args.resume))
    except (OSError, UnicodeError, PDFExtractionError) as error:
        parser.error(str(error))
    if not resume.text:
        parser.error("No selectable text found. Supply a text-based PDF.")
    result = skill_gap_analysis(resume.skills, description)
    result["text_overlap_indicator"] = text_overlap_score(resume.text, description)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--pdf-worker"]:
        raise SystemExit(pdf_worker_main())
    main()
