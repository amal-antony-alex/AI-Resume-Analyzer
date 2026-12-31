"""PDF extraction and conservative resume detail parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import BinaryIO

from pdfminer.high_level import extract_text

from skills import extract_skill_evidence, extract_skills


MAX_PDF_PAGES = 20
NOT_FOUND = "Not confidently identified"
_EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
_NAME_PATTERN = re.compile(
    r"^[A-Z][A-Z.'’\-]*(?:\s+[A-Z][A-Z.'’\-]*){1,4}$", re.IGNORECASE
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


def extract_resume_text(source: str | BinaryIO) -> str:
    """Extract at most the first 20 pages from a PDF path or binary stream."""
    return extract_text(source, maxpages=MAX_PDF_PAGES).strip()


def _find_name(text: str) -> str:
    for line in (line.strip() for line in text.splitlines() if line.strip()):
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
