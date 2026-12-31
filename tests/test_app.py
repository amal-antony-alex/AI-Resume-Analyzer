from streamlit.testing.v1 import AppTest


def test_app_starts_without_an_uploaded_resume():
    app = AppTest.from_file("App.py").run()
    assert not app.exception
