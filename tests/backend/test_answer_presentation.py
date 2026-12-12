"""Answers ask for a missing format, report progress, and describe close gaps honestly."""

from types import SimpleNamespace

from backend.app.cricket_analytics.comparison_insights import _margin
from backend.app.multiformat.answers import _two_way_sentence
from backend.app.services.chat_service import (
    ChatHistoryTurn,
    ChatReply,
    ChatService,
    ConversationState,
    names_format,
)
from backend.app.services.progress import report, reporting


class _Gemini:
    def is_configured(self):
        return False


class _RecordingChat(ChatService):
    """Stops before the database so only the format decision is tested."""

    answered: list

    def _reply(self, message, history, conversation_state=None):
        self.answered.append(message)
        return ChatReply(mode="analysis", message="answered", conversation_state=conversation_state)


def _chat(ask_for_format=True, records_available=True):
    chat = _RecordingChat(
        repository=None,
        query_handler=None,
        gemini_client=_Gemini(),
        multiformat=SimpleNamespace(service=object()) if records_available else None,
        ask_for_format=ask_for_format,
    )
    chat.answered = []
    return chat, chat.answered


QUESTION = "Compare Rohit Sharma and Virat Kohli's batting strike rate."


def test_question_without_a_format_is_asked_about():
    chat, answered = _chat()
    reply = chat.reply(QUESTION, [])
    assert reply.mode == "clarification" and not answered
    assert [o.label for o in reply.clarification_options] == [
        "ODIs", "Tests", "T20Is", "IPL", "All T20s", "All formats", "Other / several…"
    ]
    assert reply.clarification_options[1].message == (
        "Compare Rohit Sharma and Virat Kohli's batting strike rate in Tests."
    )
    assert reply.clarification_options[5].message == (
        "Compare Rohit Sharma and Virat Kohli's batting strike rate across all formats."
    )
    assert reply.conversation_state.pending_clarification.kind == "format"


def test_typed_format_reply_completes_the_original_question():
    chat, answered = _chat()
    state = chat.reply(QUESTION, []).conversation_state
    reply = chat.reply("Tests", [], state)
    assert answered == ["Compare Rohit Sharma and Virat Kohli's batting strike rate in Tests."]
    # Nothing else was remembered, so the completed question is answered as a fresh one.
    assert reply.conversation_state is None


def test_other_button_asks_for_typing_then_takes_several_formats():
    chat, answered = _chat()
    asked = chat.reply(QUESTION, [])
    other = asked.clarification_options[-1]
    prompt = chat.reply(other.message, [], asked.conversation_state)
    assert prompt.mode == "clarification" and not prompt.clarification_options and not answered
    assert "IPL, The Hundred and BBL" in prompt.message
    chat.reply("IPL, The Hundred and BBL", [], prompt.conversation_state)
    assert answered == ["Compare Rohit Sharma and Virat Kohli's batting strike rate in IPL, The Hundred and BBL."]


def test_t20_on_its_own_asks_which_t20():
    chat, answered = _chat()
    reply = chat.reply("Virat Kohli runs in T20s", [])
    assert reply.mode == "clarification" and not answered
    assert [(o.label, o.message) for o in reply.clarification_options] == [
        ("T20Is only", "Virat Kohli runs in T20Is"),
        ("All T20 cricket", "Virat Kohli runs in all T20 cricket"),
    ]
    chat.reply("T20Is only", [], reply.conversation_state)
    assert answered == ["Virat Kohli runs in T20Is"]


def test_typed_t20_and_ipl_reply_asks_which_t20_then_keeps_both():
    chat, answered = _chat()
    asked = chat.reply("Virat Kohli runs", [])
    which = chat.reply("t20 and ipl both", [], asked.conversation_state)
    assert [o.label for o in which.clarification_options] == ["T20Is only", "All T20 cricket"]
    chat.reply(which.clarification_options[0].message, [], which.conversation_state)
    assert answered == ["Virat Kohli runs in T20Is and ipl both."]


def test_named_t20_competitions_are_not_asked_about():
    chat, answered = _chat()
    for question in ("Kohli runs in T20Is", "Kohli runs in all T20s", "Root runs in the T20 Blast",
                     "Kohli runs in the T20 World Cup", "Kohli runs in the IPL"):
        assert chat.reply(question, []).mode == "analysis", question
    assert len(answered) == 5


def test_new_question_instead_of_a_format_choice_is_answered_normally():
    chat, answered = _chat()
    state = chat.reply(QUESTION, []).conversation_state
    chat.reply("How many IPL runs has Kohli scored?", [], state)
    assert answered == ["How many IPL runs has Kohli scored?"]


def test_format_is_not_asked_when_already_known_or_not_needed():
    chat, answered = _chat()
    chat.reply("Compare Rohit and Kohli's ODI strike rate", [])
    chat.reply("Kohli's IPL strike rate", [])
    chat.reply("What is a googly?", [])
    # A follow-up in a conversation that already named a format keeps that format.
    chat.reply("What about Rohit's average?", [ChatHistoryTurn(role="user", content="Kohli's average in ODIs")])
    assert len(answered) == 4
    for chat, _ in (_chat(ask_for_format=False), _chat(records_available=False)):
        assert chat.reply(QUESTION, []).mode == "analysis"


def test_names_format_recognises_formats_and_competitions():
    for question in (
        "Kohli ODI runs", "Root in Tests", "Buttler T20I", "Kohli IPL", "Mandhana WPL runs",
        "Kohli across all formats", "Who took the most wickets in the Women’s Premier League?",
    ):
        assert names_format(question), question
    assert not names_format(QUESTION)
    assert not names_format("Mandhana women's runs")


def test_unrecognized_womens_competition_does_not_use_mens_odi_records():
    chat, answered = _chat()
    for history in ([], [ChatHistoryTurn(role="user", content="Who took the most wickets in ODIs?")]):
        reply = chat.reply("Who took the most wickets in the Women’s Premier Leegue?", history)
        assert reply.mode == "clarification"
        assert "Which format" in reply.message
    assert not answered


def test_progress_is_reported_only_to_a_listener():
    report("nobody is listening")  # must not fail
    heard = []
    with reporting(heard.append):
        _chat()[0].reply("Kohli IPL runs", [])
    assert heard[0] == "Reading your question"


def test_comparison_wording_reflects_the_size_of_the_gap():
    assert _margin(93.51, 92.64) == ", but only just"
    assert _margin(250, 100) == " by a clear margin"
    assert _margin(110, 100) == ""
    assert _two_way_sentence(
        [(57.06, "RG Sharma — Tests"), (55.58, "V Kohli — Tests")], "strike_rate", False
    ) == "RG Sharma has a higher strike rate than V Kohli in Tests: 57.06 vs 55.58."
    assert _two_way_sentence(
        [(6.57, "JJ Bumrah — T20Is"), (7.74, "MA Starc — T20Is")], "economy", True
    ) == "JJ Bumrah has a much lower economy than MA Starc in T20Is: 6.57 vs 7.74."
    assert _two_way_sentence([(1, "A — Tests"), (2, "A — ODIs")], "runs", False) is None


def test_pending_format_state_survives_a_round_trip():
    chat, _ = _chat()
    state = chat.reply(QUESTION, []).conversation_state
    restored = ConversationState.model_validate(state.model_dump(mode="json"))
    assert restored.pending_clarification.original_message == QUESTION


def test_chosen_format_question_is_answered_like_a_fresh_question(monkeypatch):
    """Regression: clicking 'ODIs' once led the ODI rules to ask 'Which ODI venue do you mean?'."""
    from backend.app.bootstrap import get_services

    monkeypatch.setenv("CRICATLAS_ASK_FOR_FORMAT", "true")
    get_services.cache_clear()
    try:
        chat = get_services()["chat_service"]
        asked = chat.reply(QUESTION, [])
        if asked.mode != "clarification":
            import pytest
            pytest.skip("the all-format records are not on this computer")
        reply = chat.reply(asked.clarification_options[0].message, [], asked.conversation_state)
        assert reply.mode == "analysis", reply.message
        fresh = chat.reply(f"{QUESTION.rstrip('?')} in ODIs?", [])
        assert reply.query_response.tables == fresh.query_response.tables
        assert reply.message == fresh.message
    finally:
        get_services.cache_clear()
