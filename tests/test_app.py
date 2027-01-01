from streamlit.testing.v1 import AppTest


def test_app_starts_without_an_uploaded_resume():
    app = AppTest.from_file("App.py").run()
    assert not app.exception
    assert "sensitive personal information" in app.info[0].value


def test_about_page_explains_streamlit_community_cloud_limits():
    app = AppTest.from_file("App.py").run()
    app.sidebar.selectbox[0].select("About and privacy").run()

    assert not app.exception
    assert "sensitive personal information" in app.warning[0].value
