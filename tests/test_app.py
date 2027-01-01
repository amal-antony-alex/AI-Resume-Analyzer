from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "App.py"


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
