from pathlib import Path

from streamlit import config
from streamlit.testing.v1 import AppTest

from resume_parser import MAX_PDF_BYTES

APP_PATH = Path(__file__).resolve().parents[1] / "App.py"


def _synthetic_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("ascii")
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


def test_streamlit_upload_limit_matches_parser_limit():
    assert config.get_option("server.maxUploadSize") * 1024 * 1024 == MAX_PDF_BYTES


def test_app_starts_without_an_uploaded_resume():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not app.exception
    assert "sensitive personal information" in app.info[0].value


def test_about_page_explains_streamlit_community_cloud_limits():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.sidebar.selectbox[0].select("About and privacy").run()

    assert not app.exception
    assert "sensitive personal information" in app.warning[0].value


def test_clear_action_resets_job_description_widget_state():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.text_area[0].set_value("Synthetic job description").run()

    app.button[0].click().run()

    assert not app.exception
    assert app.text_area[0].value == ""
    assert app.text_area[0].key == "job-description-1"


def test_experimental_classifier_ui_only_shows_job_role_prediction():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.file_uploader[0].upload(
        "synthetic-resume.pdf",
        _synthetic_pdf("Taylor Example taylor@example.com Python JavaScript"),
        "application/pdf",
    ).run()

    assert not app.exception
    assert app.checkbox[0].label == "Show experimental job-role prediction"
    app.checkbox[0].check().run()

    assert not app.exception
    assert [metric.label for metric in app.metric] == ["Experimental job-role category"]


def test_skill_analysis_treats_explicit_or_pair_as_one_requirement():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.text_area[0].set_value("JavaScript or TypeScript accepted.").run()
    app.file_uploader[0].upload(
        "synthetic-resume.pdf",
        _synthetic_pdf("Taylor Example taylor@example.com TypeScript"),
        "application/pdf",
    ).run()

    assert not app.exception
    required_coverage = next(
        metric for metric in app.metric if metric.label == "Required skill coverage"
    )
    assert required_coverage.value == "100.0%"
    assert any("count as one alternative requirement" in item.value for item in app.caption)
