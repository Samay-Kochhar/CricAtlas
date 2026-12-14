"""The chat page shows each answer once, offers format choices as buttons and reports progress."""

from streamlit.testing.v1 import AppTest

import streamlit_app
from backend.app.domain.evidence_models import (
    EvidenceStatus,
    QueryInterpretation,
    QueryResponse,
    SummaryBlock,
    TableBlock,
)
from backend.app.services.chat_service import ChatReply, ClarificationOption

ANSWER = "Virat Kohli scored faster than Rohit Sharma, but only just: 93.51 vs 92.64."


class Chat:
    def __init__(self):
        self.questions = []

    def reply(self, question, history):
        from backend.app.services.progress import report

        self.questions.append(question)
        report("Calculating the answer from the ODI records")
        if "ODIs" not in question:
            return ChatReply(
                mode="clarification",
                message="Which format do you mean?",
                clarification_options=[
                    ClarificationOption(label="ODIs", message=question.rstrip(".") + " in ODIs."),
                    ClarificationOption(label="Tests", message=question.rstrip(".") + " in Tests."),
                ],
            )
        response = QueryResponse(
            status=EvidenceStatus.supported,
            interpretation=QueryInterpretation(original_question=question, query_class="comparison"),
            summaries=[SummaryBlock(title="Answer", body=ANSWER)],
            tables=[TableBlock(title="Player comparison", columns=["player", "strike_rate", "delivery_rows"],
                               rows=[["Virat Kohli", 93.51, 15000]])],
        )
        return ChatReply(mode="analysis", message=ANSWER + "\n\nPlayer comparison\n...", query_response=response)


def test_format_choice_button_answers_once_without_status_badge(monkeypatch):
    chat = Chat()
    monkeypatch.setattr(streamlit_app, "apply_cloud_secrets", lambda: None)
    monkeypatch.setattr(streamlit_app, "_prepare_cricket_records", lambda *_: None)
    monkeypatch.setattr(streamlit_app, "initialize_services", lambda *_: {"chat_service": chat})
    app = AppTest.from_string("from streamlit_app import render_page\nrender_page()").run(timeout=30)
    assert all("database" not in button.label for button in app.button)

    app.chat_input[0].set_value("Compare Rohit Sharma and Virat Kohli's batting strike rate.").run(timeout=30)
    assert not app.exception
    labels = [button.label for button in app.button]
    assert "ODIs" in labels and "Tests" in labels

    next(button for button in app.button if button.label == "ODIs").click().run(timeout=30)
    assert not app.exception
    assert chat.questions[-1] == "Compare Rohit Sharma and Virat Kohli's batting strike rate in ODIs."
    page_text = " ".join(m.value for m in app.markdown)
    assert page_text.count("93.51 vs 92.64") == 1, "the answer must not be repeated in a card"
    assert "<span class='status-pill'>" not in page_text and "Supported" not in page_text
    table = app.dataframe[0].value
    assert list(table.columns) == ["Player", "Strike rate"]


def test_column_labels_are_readable():
    assert streamlit_app.column_label("dot_ball_pct") == "Dot ball %"
    assert streamlit_app.column_label("first_match") == "First match"
    assert streamlit_app.column_label("Batting Strike Rate") == "Batting Strike Rate"
