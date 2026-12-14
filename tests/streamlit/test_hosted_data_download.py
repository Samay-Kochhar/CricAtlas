from threading import Event

from streamlit.testing.v1 import AppTest

from backend.app.services.chat_service import ChatReply
import duckdb

import scripts.bootstrap_multiformat as bootstrap
import streamlit_app


def test_new_host_shows_chat_before_records_are_needed(monkeypatch, tmp_path):
    target = tmp_path / "cricket_all.duckdb"
    monkeypatch.setenv("MULTIFORMAT_DUCKDB_PATH", str(target))
    monkeypatch.setattr(streamlit_app, "apply_cloud_secrets", lambda: None)
    monkeypatch.setenv("CRICATLAS_RECORDS_GIT_REPOSITORY", "test/records")
    calls = []
    started = Event()
    release = Event()

    def download(path):
        calls.append(path)
        started.set()
        assert release.wait(5)
        pending = path.with_suffix(".pending")
        with duckdb.connect(str(pending)) as connection:
            connection.execute("CREATE SCHEMA analytics")
            connection.execute("CREATE TABLE analytics.coverage_summary AS SELECT 'ODI' AS format")
            connection.execute("CREATE TABLE analytics.deliveries AS SELECT 'example' AS match_id")
            connection.execute("CREATE TABLE analytics.deliveries_v1 AS SELECT 'example' AS p_match")
            connection.execute("CREATE TABLE analytics.player_lookup AS SELECT 'Virat Kohli' AS player_name")
        pending.replace(path)

    monkeypatch.setattr(bootstrap, "ensure_multiformat_database", download)
    class Chat:
        def reply(self, question, history):
            assert target.is_file()
            return ChatReply(mode="conversation", message="Ready")

    monkeypatch.setattr(streamlit_app, "initialize_services", lambda *_: {"chat_service": Chat()})
    try:
        app = AppTest.from_string("from streamlit_app import render_page\nrender_page()").run()
        assert not app.exception and not app.error
        assert started.wait(1)
        assert app.chat_input and not target.exists()
    finally:
        release.set()
    app.chat_input[0].set_value("IPL runs").run()
    assert not app.exception and calls == [target]
    assert app.session_state.messages[-1]["content"] == "Ready"
    app.chat_input[0].set_value("IPL wickets").run()
    assert calls == [target]


def test_failed_download_explains_problem_instead_of_showing_odi_only(monkeypatch, tmp_path):
    monkeypatch.setenv("MULTIFORMAT_DUCKDB_PATH", str(tmp_path / "absent.duckdb"))
    monkeypatch.setattr(streamlit_app, "apply_cloud_secrets", lambda: None)

    def unavailable(path):
        raise OSError("download unavailable")

    monkeypatch.setattr(bootstrap, "ensure_multiformat_database", unavailable)
    app = AppTest.from_string("from streamlit_app import render_page\nrender_page()").run()
    assert not app.exception
    assert app.chat_input and not app.error
    app.chat_input[0].set_value("IPL runs").run()
    assert not app.exception
    message = app.session_state.messages[-1]["content"]
    assert "could not prepare the cricket records" in message
    assert "try again" in message
