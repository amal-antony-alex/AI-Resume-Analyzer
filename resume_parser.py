"""PDF extraction and conservative resume detail parsing."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from skills import extract_skill_evidence, extract_skills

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
            [sys.executable, "-m", "resume_parser_worker"],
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
