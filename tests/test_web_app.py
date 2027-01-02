import base64
import json
from io import BytesIO
from pathlib import Path

import web_app


def _synthetic_pdf(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("ascii")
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


def _request(path: str, method: str = "GET", payload: bytes = b""):
    response = {}
    body = b"".join(
        web_app.app(
            {
                "CONTENT_LENGTH": str(len(payload)),
                "PATH_INFO": path,
                "REQUEST_METHOD": method,
                "wsgi.input": BytesIO(payload),
            },
            lambda status, headers: response.update(status=status, headers=dict(headers)),
        )
    )
    return response, body


def test_vercel_entrypoint_and_homepage_are_a_i_m_s_branded():
    import tomllib

    config = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert config["tool"]["vercel"]["entrypoint"] == "web_app:app"
    response, body = _request("/")
    assert response["status"] == "200 OK"
    assert b"A.I.M.S." in body
    assert response["headers"]["Content-Type"].startswith("text/html")


def test_static_assets_are_served():
    for path, expected in (("/app.css", b"--jet"), ("/app.js", b"Analysis complete.")):
        response, body = _request(path)
        assert response["status"] == "200 OK"
        assert expected in body


def test_analyze_returns_skill_comparison_without_resume_identity_or_text():
    pdf = _synthetic_pdf("Taylor Example\ntaylor@example.com\nPython")
    payload = json.dumps(
        {
            "pdf": base64.b64encode(pdf).decode("ascii"),
            "description": "Python and SQL are required. AWS is preferred.",
        }
    ).encode("utf-8")
    response, body = _request("/api/analyze", "POST", payload)
    result = json.loads(body)

    assert response["status"] == "200 OK"
    assert result["resume_skills"] == ["Python"]
    assert result["matched_required"] == ["Python"]
    assert result["missing_required"] == ["SQL"]
    assert result["missing_preferred"] == ["AWS"]
    assert "Taylor Example" not in body.decode()
    assert "taylor@example.com" not in body.decode()
    assert "resume_text" not in result


def test_analyze_rejects_invalid_payloads_and_oversized_requests():
    invalid, invalid_body = _request("/api/analyze", "POST", b"not-json")
    oversized, oversized_body = _request(
        "/api/analyze", "POST", b" " * (web_app.MAX_BODY_SIZE + 1)
    )

    assert invalid["status"] == "400 Bad Request"
    assert json.loads(invalid_body)["error"]
    assert oversized["status"] == "413 Payload Too Large"
    assert json.loads(oversized_body)["error"]


def test_unknown_path_returns_not_found():
    response, _ = _request("/not-found")
    assert response["status"] == "404 Not Found"
