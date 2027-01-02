"""WSGI entry point for A.I.M.S. — ATS Intelligence & Matching Suite."""

import base64
import binascii
import json
import os
from io import BytesIO
from pathlib import Path

from resume_analysis import text_overlap_score
from resume_parser import PDFExtractionError, parse_resume
from skills import skill_gap_analysis

MAX_PDF_SIZE = 3 * 1024 * 1024
MAX_BODY_SIZE = 4_400_000
WEB = Path(__file__).resolve().parent / "web"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}


def respond(start_response, status, body, content_type="application/json"):
    start_response(status, [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
    ])
    return [body]


def error(start_response, status, message):
    return respond(start_response, status, json.dumps({"error": message}).encode())


def analyze_request(environ, start_response):
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < length <= MAX_BODY_SIZE:
            return error(start_response, "413 Payload Too Large", "Use a PDF up to 3 MiB.")
        payload = json.loads(environ["wsgi.input"].read(length))
        if not isinstance(payload, dict):
            raise TypeError
        pdf = base64.b64decode(payload["pdf"], validate=True)
        description = payload.get("description", "")
        if not isinstance(description, str) or len(description) > 30_000:
            return error(start_response, "400 Bad Request", "Keep the job description under 30,000 characters.")
    except (ValueError, TypeError, KeyError, binascii.Error):
        return error(start_response, "400 Bad Request", "Provide a PDF and a job description as text.")
    if len(pdf) > MAX_PDF_SIZE:
        return error(start_response, "413 Payload Too Large", "Use a PDF up to 3 MiB.")
    if not pdf.startswith(b"%PDF-"):
        return error(start_response, "400 Bad Request", "Choose a valid PDF file.")
    try:
        resume = parse_resume(BytesIO(pdf))
    except PDFExtractionError:
        return error(start_response, "422 Unprocessable Content", "The PDF could not be read within the processing limits.")
    if not resume.text:
        return error(start_response, "422 Unprocessable Content", "Use a PDF with selectable text.")
    result = {"resume_skills": resume.skills}
    if description.strip():
        result.update(skill_gap_analysis(resume.skills, description))
        result["text_overlap_indicator"] = text_overlap_score(resume.text, description)
    return respond(start_response, "200 OK", json.dumps(result).encode())


def app(environ, start_response):
    path = environ["PATH_INFO"]
    method = environ["REQUEST_METHOD"]
    if method == "POST" and path == "/api/analyze":
        return analyze_request(environ, start_response)
    if method == "GET" and path in ASSETS:
        filename, content_type = ASSETS[path]
        return respond(start_response, "200 OK", (WEB / filename).read_bytes(), content_type)
    return error(start_response, "404 Not Found", "Page not found.")


if __name__ == "__main__":
    from wsgiref.simple_server import make_server

    port = int(os.environ.get("AIMS_PORT", "3000"))
    with make_server("127.0.0.1", port, app) as server:
        print(f"A.I.M.S. at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
