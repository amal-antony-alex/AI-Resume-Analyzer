import subprocess
from io import BytesIO, StringIO
from types import SimpleNamespace

import pytest

import resume_parser
import resume_parser_worker
from resume_parser import (
    MAX_PDF_BYTES,
    NOT_FOUND,
    PDF_EXTRACTION_TIMEOUT_SECONDS,
    PDFExtractionError,
    PDFExtractionTimeoutError,
    parse_resume,
    parse_resume_text,
)
from resume_parser_worker import _BoundedBytesIO, _OutputLimitExceeded


def test_text_parser_extracts_name_email_and_skills():
    data = parse_resume_text(
        "Resume\nAmal Antony Alex\namal@example.com\nPython, JavaScript, SQL"
    )
    assert data.name == "Amal Antony Alex"
    assert data.email == "amal@example.com"
    assert data.skills == ["JavaScript", "Python", "SQL"]
    assert "Python" in data.skill_evidence
    assert "Python" in data.skill_evidence["Python"]
    assert data.text.startswith("Resume")


def test_name_is_not_guessed_from_section_heading_or_empty_text():
    assert parse_resume_text("Skills\nPython").name == NOT_FOUND
    assert parse_resume_text("Senior Software Engineer\nPython").name == NOT_FOUND
    empty = parse_resume_text("  \n  ")
    assert empty.name == NOT_FOUND
    assert empty.email == NOT_FOUND
    assert empty.skills == []


def test_name_parser_supports_unicode_letters_and_name_particles():
    data = parse_resume_text(
        "Curriculum Vitae\nZoë D’Arcy de Silva\nzoe@example.com\nPython"
    )
    assert data.name == "Zoë D’Arcy de Silva"
    assert data.email == "zoe@example.com"
    decomposed = parse_resume_text("Zoe\u0308 D'Arcy de Silva\nzoe@example.com")
    assert decomposed.name == "Zoë D'Arcy de Silva"


def test_pdf_extraction_runs_in_isolated_worker_with_timeout(monkeypatch):
    calls = []
    monkeypatch.setenv("RESUME_ANALYZER_TEST_SECRET", "must-not-reach-worker")

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, b"Taylor Example\nPython", b"")

    monkeypatch.setattr(resume_parser.subprocess, "run", fake_run)
    result = resume_parser.extract_resume_text(BytesIO(b"synthetic-pdf-bytes"))

    assert result == "Taylor Example\nPython"
    assert len(calls) == 1
    assert calls[0][0][1:] == ["-m", "resume_parser_worker"]
    assert calls[0][1]["timeout"] == PDF_EXTRACTION_TIMEOUT_SECONDS
    assert calls[0][1]["input"] == b"synthetic-pdf-bytes"
    assert "RESUME_ANALYZER_TEST_SECRET" not in calls[0][1]["env"]
    assert "PYTHONPATH" not in calls[0][1]["env"]


def test_oversized_pdf_is_rejected_before_worker_start(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("worker should not run for an oversized PDF")

    monkeypatch.setattr(resume_parser.subprocess, "run", fail_if_called)
    with pytest.raises(PDFExtractionError, match="10 MB"):
        resume_parser.extract_resume_text(BytesIO(b"x" * (MAX_PDF_BYTES + 1)))


def test_extraction_worker_output_limit_is_reported(monkeypatch):
    command = ["python", "-m", "resume_parser_worker"]

    def report_output_limit(*args, **kwargs):
        return subprocess.CompletedProcess(command, 3, b"", b"")

    monkeypatch.setattr(resume_parser.subprocess, "run", report_output_limit)
    with pytest.raises(PDFExtractionError, match="1 MB processing limit"):
        resume_parser.extract_resume_text(BytesIO(b"synthetic-pdf-bytes"))


def test_worker_bounded_stream_rejects_output_above_byte_cap(monkeypatch):
    monkeypatch.setattr("resume_parser_worker.MAX_EXTRACTED_TEXT_BYTES", 4)
    output = _BoundedBytesIO()

    assert output.write(b"1234") == 4
    with pytest.raises(_OutputLimitExceeded):
        output.write(b"5")


def test_worker_enforces_output_cap_during_synthetic_pdf_extraction(monkeypatch):
    monkeypatch.setattr(resume_parser_worker, "MAX_EXTRACTED_TEXT_BYTES", 4)
    stderr = StringIO()
    stdout = BytesIO()
    monkeypatch.setattr(
        resume_parser_worker.sys,
        "stdin",
        SimpleNamespace(buffer=BytesIO(_one_page_pdf("Taylor Example"))),
    )
    monkeypatch.setattr(
        resume_parser_worker.sys, "stdout", SimpleNamespace(buffer=stdout)
    )
    monkeypatch.setattr(resume_parser_worker.sys, "stderr", stderr)

    assert resume_parser_worker.main() == 3
    assert "1 MB processing limit" in stderr.getvalue()


def test_pdf_worker_timeout_is_reported(monkeypatch):
    def time_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(resume_parser.subprocess, "run", time_out)
    with pytest.raises(PDFExtractionTimeoutError, match="time limit"):
        resume_parser.extract_resume_text(BytesIO(b"synthetic-pdf-bytes"))


def _one_page_pdf(text: str) -> bytes:
    escaped_lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in text.splitlines()
    ]
    text_ops = ["BT /F1 12 Tf 72 720 Td"]
    for index, line in enumerate(escaped_lines):
        if index:
            text_ops.append("0 -16 Td")
        text_ops.append(f"({line}) Tj")
    text_ops.append("ET")
    stream = (" ".join(text_ops) + "\n").encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def test_real_synthetic_pdf_is_extracted_and_parsed():
    data = parse_resume(BytesIO(_one_page_pdf("Taylor Example\ntaylor@example.com\nPython JavaScript")))
    assert data.name == "Taylor Example"
    assert data.email == "taylor@example.com"
    assert data.skills == ["JavaScript", "Python"]


def test_textless_pdf_returns_empty_text_for_unsupported_scanned_pdf_message():
    data = parse_resume(BytesIO(_one_page_pdf("")))
    assert data.text == ""
    assert data.skills == []


def test_malformed_pdf_raises_a_pdf_parser_error():
    with pytest.raises(PDFExtractionError, match="damaged"):
        parse_resume(BytesIO(b"not a PDF"))
