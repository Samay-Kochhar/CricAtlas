"""Exercise long-running sessions, failed requests, and navigation costs without AI calls."""
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import streamlit_app
from backend.app.services.chat_service import ChatReply


def test_services_refresh_when_multiformat_data_arrives(monkeypatch, tmp_path):
    monkeypatch.setattr(streamlit_app, 'ROOT', tmp_path)
    monkeypatch.delenv('MULTIFORMAT_DUCKDB_PATH', raising=False)
    database = tmp_path / 'data/cricket_all.duckdb'
    database.parent.mkdir()
    streamlit_app.initialize_services.clear()
    with patch('backend.app.bootstrap.get_services') as factory:
        factory.side_effect = lambda: {'multiformat_available': database.exists()}
        assert not streamlit_app.initialize_services()['multiformat_available']
        database.write_bytes(b'fixture')
        assert streamlit_app.initialize_services()['multiformat_available']
        assert factory.call_count == 2
        assert streamlit_app.initialize_services()['multiformat_available']
        assert factory.call_count == 2, 'Unchanged data must keep the warm service bundle'
    streamlit_app.initialize_services.clear()


@pytest.mark.parametrize('failure', ['exception', 'empty'])
def test_chat_failure_is_visible_and_survives_a_rerun(monkeypatch, failure):
    class Chat:
        def reply(self, question, history):
            if failure == 'exception':
                raise TimeoutError('private transport details')
            return ChatReply(mode='conversation', message='')

    monkeypatch.setattr(streamlit_app, 'apply_cloud_secrets', lambda: None)
    monkeypatch.setattr(streamlit_app, '_prepare_cricket_records', lambda *_: None)
    monkeypatch.setattr(streamlit_app, 'initialize_services', lambda *_: {'chat_service': Chat()})
    app = AppTest.from_string('from streamlit_app import render_page\nrender_page()').run()
    app.chat_input[0].set_value('How many IPL runs has Kohli scored?').run()
    assert not app.exception
    messages = app.session_state.messages
    assert len(messages) == 2 and messages[-1]['role'] == 'assistant'
    assert 'try again' in messages[-1]['content'].lower()
    assert 'private transport details' not in messages[-1]['content']
    app.run()
    assert any('try again' in m.value.lower() for m in app.markdown)


def test_matchup_navigation_does_not_initialize_chat(monkeypatch):
    class Repository:
        def list_player_names(self): return ['Virat Kohli', 'Jasprit Bumrah']
        def list_venues(self): return ['The Oval']

    def no_chat(*args):
        raise AssertionError('Opening Matchups must not initialize chat or its model/data indexes')

    monkeypatch.setattr(streamlit_app, 'apply_cloud_secrets', lambda: None)
    monkeypatch.setattr(streamlit_app, '_prepare_cricket_records', lambda *_: None)
    monkeypatch.setattr(streamlit_app, 'initialize_services', no_chat)
    monkeypatch.setattr(streamlit_app, 'initialize_player_explorer_services', lambda *_: {'repository': Repository()})
    app = AppTest.from_string('from streamlit_app import render_page\nrender_page()').run()
    app.sidebar.radio[0].set_value('Matchups').run()
    assert not app.exception
    assert not app.error
    assert any(s.label == 'Batter' for s in app.selectbox)



def test_rerun_recovers_an_interrupted_question(monkeypatch):
    monkeypatch.setattr(streamlit_app, 'apply_cloud_secrets', lambda: None)
    app = AppTest.from_string('from streamlit_app import render_page\nrender_page()').run()
    app.session_state.messages = [{'role': 'user', 'content': 'IPL runs'}]
    app.run()
    assert not app.exception
    assert "stopped before it finished" in app.session_state.messages[-1]['content']
    app.run()
    assert len(app.session_state.messages) == 2
    assert any(button.label == "Retry question" for button in app.button)
    assert app.session_state.history == []



def test_rerun_uses_the_reply_from_the_existing_job(monkeypatch):
    monkeypatch.setattr(streamlit_app, 'apply_cloud_secrets', lambda: None)
    app = AppTest.from_string('from streamlit_app import render_page\nrender_page()').run()
    app.session_state.messages = [{'role': 'user', 'content': 'IPL runs'}]
    app.session_state[streamlit_app.ANSWER_JOB_KEY] = streamlit_app.AnswerJob(
        lambda: ChatReply(mode='conversation', message='The original job finished')
    )
    app.run()
    assert not app.exception
    assert [message['content'] for message in app.session_state.messages] == [
        'IPL runs', 'The original job finished',
    ]


def test_slow_chat_stops_with_a_visible_reply(monkeypatch):
    from threading import Event

    release = Event()

    def slow_reply(question, *_):
        release.wait(5)
        assert question == 'IPL runs'
        return ChatReply(mode='conversation', message='Late reply')

    monkeypatch.setattr(streamlit_app, 'apply_cloud_secrets', lambda: None)
    monkeypatch.setattr(streamlit_app, '_produce_chat_reply', slow_reply)
    monkeypatch.setattr(streamlit_app, 'ANSWER_TIMEOUT_SECONDS', 0.02)
    try:
        app = AppTest.from_string('from streamlit_app import render_page\nrender_page()').run()
        app.chat_input[0].set_value('IPL runs').run()
        assert not app.exception
        assert 'ran out of time' in app.session_state.messages[-1]['content']
        app.run()
        assert len(app.session_state.messages) == 2
        release.set()
        retry = next(button for button in app.button if button.label == "Retry question")
        retry.click().run()
        assert app.session_state.messages[-1]['content'] == 'Late reply'
    finally:
        release.set()
