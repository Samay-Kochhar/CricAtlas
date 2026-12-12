from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.bootstrap import get_services
from backend.app.config import AppConfig
from backend.app.cricket_analytics.semantic_service import SemanticAnalyticsService
from backend.app.db.repository import AnalyticsRepository
from backend.app.main import app
from backend.app.services.chat_service import ChatService


class FakeGeminiClient:
    def is_configured(self) -> bool:
        return False

    def generate_text(self, prompt: str, prefer_complex: bool = False) -> str | None:
        return None


@pytest.fixture()
def client() -> Iterator[TestClient]:
    config = AppConfig.from_env()
    repository = AnalyticsRepository(config.duckdb_path)
    gemini = FakeGeminiClient()
    semantic = SemanticAnalyticsService(repository=repository, gemini_client=gemini, app_env="development")
    chat_service = ChatService(repository=repository, query_handler=semantic.answer_question, gemini_client=gemini)
    app.dependency_overrides[get_services] = lambda: {
        "repository": repository,
        "query_handler": semantic.answer_question,
        "chat_service": chat_service,
    }
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "message,expected_operation",
    [
        ("what is dot ball percentage of virat kohli?", "aggregate"),
        ("Where does Hardik Pandya score the most and on which shots?", "batting_profile"),
        ("Which bowler has dismissed David Miller most often?", "aggregate"),
        ("Which bowler has the biggest difference between powerplay and death-over economy?", "split_compare"),
    ],
)
def test_chat_path_answers_phase1_question_shapes(
    client: TestClient,
    message: str,
    expected_operation: str,
) -> None:
    response = client.post("/api/chat", json={"message": message, "history": []})

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] == "supported"
    assert expected_operation in str(payload["query_response"]["interpretation"]["filters"].values())
    assert "ON_DRIVE" not in str(payload)


def test_short_ground_name_preserves_the_venue_filter(client: TestClient) -> None:
    reply = client.post(
        "/api/chat",
        json={"message": "What is Trent Boult’s bowling economy at Eden Park in ODIs?", "history": []},
    ).json()
    result = reply["query_response"]
    assert result["status"] == "supported"
    assert result["interpretation"]["filters"]["venue"] == "Eden Park, Auckland"
    assert result["tables"][0]["rows"][0][1:4] == [5.25, 280, 320]


def test_chat_named_batter_scoring_by_line_keeps_batter_perspective(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={"message": "Which line does Virat Kohli score most against?", "history": []},
    )

    assert response.status_code == 200
    payload = response.json()
    result = payload["query_response"]
    filters = result["interpretation"]["filters"]

    assert payload["mode"] == "analysis"
    assert result["status"] == "supported"
    assert filters["semantic_operation"] == "aggregate"
    assert filters["semantic_metric"] == "runs_scored"
    assert filters["semantic_group_by"] == ["line"]
    assert filters["batter"] == "Virat Kohli"
    assert "Bowler" not in result["tables"][0]["columns"]


def test_chat_named_batter_dismissal_by_length_keeps_batter_filter(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={"message": "Where is David Miller dismissed most often by length?", "history": []},
    )

    assert response.status_code == 200
    payload = response.json()
    result = payload["query_response"]
    filters = result["interpretation"]["filters"]

    assert payload["mode"] == "analysis"
    assert result["status"] == "supported"
    assert filters["semantic_metric"] == "dismissals"
    assert filters["semantic_group_by"] == ["length"]
    assert filters["batter"] == "David Miller"
    assert "bowler" not in filters
    assert result["tables"][0]["columns"][:2] == ["Length", "Dismissals"]


def test_chat_named_bowler_dot_count_by_length_uses_bowler_denominator(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={"message": "How many dot balls does Bumrah bowl by length?", "history": []},
    )

    assert response.status_code == 200
    payload = response.json()
    result = payload["query_response"]
    filters = result["interpretation"]["filters"]

    assert payload["mode"] == "analysis"
    assert result["status"] == "supported"
    assert filters["semantic_metric"] == "bowler_dot_balls"
    assert filters["semantic_group_by"] == ["length"]
    assert filters["bowler"] == "Jasprit Bumrah"
    assert "batter" not in filters
    assert result["tables"][0]["columns"][:3] == [
        "Length",
        "Bowler Dot Balls",
        "Legal Balls",
    ]
    repository = AnalyticsRepository(AppConfig.from_env().duckdb_path)
    dots, balls = repository._fetchone(
        """
        SELECT count(*) FILTER (WHERE bowlruns = '0'), count(*)
        FROM analytics.deliveries_v1
        WHERE bowl = 'Jasprit Bumrah' AND length = 'GOOD_LENGTH' AND wide = '0' AND noball = '0'
        """
    )
    assert result["tables"][0]["rows"][0][1:3] == [dots, balls]
    assert f"{balls} legal balls" in payload["message"]


def test_chat_specific_spin_subtype_is_not_broadened_by_generic_style_wording(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": "What is Maxwell's batting strike rate against off spin bowling?",
            "history": [],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    result = payload["query_response"]

    assert payload["mode"] == "analysis"
    assert result["status"] == "supported"
    assert result["interpretation"]["filters"]["batter"] == "Glenn Maxwell"
    assert result["interpretation"]["filters"]["bowling_style"] == "off_spin"


@pytest.mark.parametrize(
    ("choice", "metric"),
    [
        ("batting strike rate", "batting_strike_rate"),
        ("bowling", "bowling_strike_rate"),
    ],
)
def test_short_metric_clarification_preserves_death_over_ranking(
    client: TestClient, choice: str, metric: str
) -> None:
    question = "Who has the highest strike rate in death overs?"
    first = client.post("/api/chat", json={"message": question, "history": []})
    first_payload = first.json()

    assert first_payload["mode"] == "clarification"
    assert first_payload["conversation_state"]["pending_clarification"] == {
        "kind": "metric",
        "original_message": question,
        "options": ["Batting strike rate", "Bowling strike rate"],
    }

    second = client.post(
        "/api/chat",
        json={
            "message": choice,
            "history": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": first_payload["message"]},
            ],
            "conversation_state": first_payload["conversation_state"],
        },
    )
    payload = second.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] == "supported"
    filters = payload["query_response"]["interpretation"]["filters"]
    assert filters["phase"] == "death"
    assert filters["semantic_metric"] == metric
    assert payload["conversation_state"]["pending_clarification"] is None
    if metric == "batting_strike_rate":
        repository = AnalyticsRepository(AppConfig.from_env().duckdb_path)
        leader, = repository._fetchone(
            """
            SELECT bat FROM analytics.deliveries_v1
            WHERE ballfaced = '1' AND CAST(over AS INTEGER) BETWEEN 41 AND 50
            GROUP BY bat HAVING count(*) >= 60
            ORDER BY sum(CAST(batruns AS INTEGER)) / count(*) DESC, count(*) DESC, bat
            LIMIT 1
            """
        )
        assert payload["query_response"]["tables"][0]["rows"][0][0] == leader


@pytest.mark.parametrize(
    "style",
    ["left-arm pace", "left-arm fast", "left arm fast bowling", "left-arm fast-medium"],
)
def test_powerplay_batting_ranking_keeps_left_arm_fast_style(
    client: TestClient, style: str
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": f"Who has the highest batting strike rate in the powerplay against {style}?",
            "history": [],
        },
    )
    payload = response.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] == "supported"
    filters = payload["query_response"]["interpretation"]["filters"]
    assert filters["phase"] == "powerplay"
    assert filters["bowling_style"] == "left_arm_pace"
    assert filters["semantic_metric"] == "batting_strike_rate"
    assert payload["query_response"]["tables"][0]["rows"][0][0] == "Shahid Afridi"


def test_chat_false_shot_leaderboard_states_scope_and_uses_reliable_default_sample(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": "Who has the worst false shot percentage against leg spinners?",
            "history": [],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    message = payload["message"]
    plan = payload["query_response"]["interpretation"]["filters"]

    assert payload["query_response"]["status"] == "supported"
    assert "against leg spin" in message.lower()
    assert "available odi dataset" not in message.lower()
    assert "minimum sample" not in message.lower()
    assert plan["bowling_style"] == "leg_spin"


def test_chat_most_yorkers_ranks_count_with_limit_and_phase_scope(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": "Show the top 3 bowlers who bowled the most yorkers at the death",
            "history": [],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    result = payload["query_response"]
    filters = result["interpretation"]["filters"]

    assert payload["mode"] == "analysis"
    assert result["status"] == "supported"
    assert filters["semantic_metric"] == "yorker_count"
    assert filters["phase"] == "death"
    assert len(result["tables"][0]["rows"]) == 3
    assert result["tables"][0]["columns"][:2] == ["Bowler", "Yorker Count"]


def test_chat_vague_best_statistics_asks_user_to_choose_a_metric(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={"message": "Who has the best statistics?", "history": []},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "clarification"
    assert payload["query_response"] is None
    assert "metric" in payload["message"].lower()
    assert [option["label"] for option in payload["clarification_options"]] == [
        "Runs scored",
        "Batting strike rate",
        "Wickets taken",
        "Economy rate",
    ]

    clarified = client.post(
        "/api/chat",
        json={
            "message": payload["clarification_options"][0]["message"],
            "history": [
                {"role": "user", "content": "Who has the best statistics?"},
                {"role": "assistant", "content": payload["message"]},
            ],
        },
    )
    clarified_payload = clarified.json()
    assert clarified_payload["mode"] == "analysis"
    assert clarified_payload["query_response"]["status"] == "supported"
    assert (
        clarified_payload["query_response"]["interpretation"]["filters"]["semantic_metric"]
        == "runs_scored"
    )


def test_unqualified_style_filtered_strike_rate_asks_for_metric_clarification(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={"message": "What is Maxwell's strike rate against off spinners?", "history": []},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "clarification"
    assert payload["suggestions"] == []
    assert [option["label"] for option in payload["clarification_options"]] == [
        "Batting strike rate",
        "Bowling strike rate",
    ]

    clarified = client.post(
        "/api/chat",
        json={
            "message": payload["clarification_options"][0]["message"],
            "history": [
                {
                    "role": "user",
                    "content": "What is Maxwell's strike rate against off spinners?",
                },
                {"role": "assistant", "content": payload["message"]},
            ],
        },
    )

    clarified_payload = clarified.json()
    assert clarified_payload["query_response"]["status"] == "supported"
    filters = clarified_payload["query_response"]["interpretation"]["filters"]
    assert filters["batter"] == "Glenn Maxwell"
    assert filters["bowling_style"] == "off_spin"
    assert filters["semantic_metric"] == "batting_strike_rate"


def test_comparison_phase_suggestion_passes_as_an_exact_history_chain(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={"message": "Compare Bumrah and Starc in death overs", "history": []},
    )
    assert first.status_code == 200
    first_payload = first.json()
    suggestion = "Compare the same players in powerplay, middle, and death overs."
    assert suggestion in first_payload["suggestions"]

    second = client.post(
        "/api/chat",
        json={
            "message": suggestion,
            "history": [
                {"role": "user", "content": "Compare Bumrah and Starc in death overs"},
                {"role": "assistant", "content": first_payload["message"]},
            ],
            "conversation_state": first_payload["conversation_state"],
        },
    )

    assert second.status_code == 200
    payload = second.json()
    assert payload["query_response"]["status"] == "supported"
    assert payload["query_response"]["interpretation"]["filters"]["comparison_view"] == "phase"
    assert len(payload["query_response"]["tables"][0]["rows"]) == 6


def test_phase_comparison_summary_leads_with_insight_instead_of_repeating_rows(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": (
                "Compare Rohit Sharma and Virat Kohli in powerplay, middle overs, and "
                "death overs at M Chinnaswamy Stadium, Bangalore and "
                "M Chinnaswamy Stadium, Bengaluru."
            ),
            "history": [],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["query_response"]["status"] == "supported"
    assert len(payload["query_response"]["tables"][0]["rows"]) == 6
    assert "Rohit Sharma scored faster than Virat Kohli in all three phases" in payload["message"]
    assert "largest strike-rate gap was at the death: 274.29 vs 123.81" in payload["message"]
    assert "The table includes" not in payload["message"]
    assert payload["message"].count("Rohit Sharma:") == 0


def test_comparison_follow_up_replaces_venue_and_preserves_structured_context(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Compare Virat Kohli and Rohit Sharma by runs scored in death overs.",
            "history": [],
        },
    )
    assert first.status_code == 200
    first_payload = first.json()
    assert first_payload["query_response"]["status"] == "supported"
    assert first_payload["conversation_state"] is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "What about at Wankhede?",
            "history": [
                {
                    "role": "user",
                    "content": "Compare Virat Kohli and Rohit Sharma by runs scored in death overs.",
                },
                {"role": "assistant", "content": first_payload["message"]},
            ],
            "conversation_state": first_payload["conversation_state"],
        },
    )

    assert second.status_code == 200
    payload = second.json()
    filters = payload["query_response"]["interpretation"]["filters"]
    assert filters["compare_players"] == ["Rohit Sharma", "Virat Kohli"]
    assert set(filters["comparison_metrics"]) == set(
        first_payload["conversation_state"]["comparison_metrics"]
    )
    assert filters["phase"] == "death"
    assert filters["venue"] == "Wankhede Stadium, Mumbai"


def test_comparison_follow_up_keeps_real_rows_when_batting_average_is_undefined(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Compare Virat Kohli and Rohit Sharma in death overs.",
            "history": [],
        },
    )
    original_state = first.json()["conversation_state"]
    assert original_state is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "What about at Eden Gardens, Kolkata?",
            "history": [],
            "conversation_state": original_state,
        },
    )

    assert second.status_code == 200
    payload = second.json()
    assert payload["query_response"]["status"] == "supported"
    table = payload["query_response"]["tables"][0]
    player_index = table["columns"].index("Player")
    average_index = table["columns"].index("Batting Average")
    rows_by_player = {row[player_index]: row for row in table["rows"]}
    assert rows_by_player["Virat Kohli"][average_index] == "N/A — not dismissed"
    assert "Rohit Sharma scored more runs than Virat Kohli by a clear margin: 110 vs 26" in payload["message"]
    assert "Rohit Sharma scored faster than Virat Kohli by a clear margin: 250 vs 100" in payload["message"]
    assert "runs from" not in payload["message"]


def test_same_stadium_venue_aliases_are_combined_without_clarification(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": "What about at chinnaswamy?",
            "history": [],
            "conversation_state": {
                "players": ["Rohit Sharma", "Virat Kohli"],
                "operation": "player_compare",
                "metric": "batting_strike_rate",
                "group_by": ["batter"],
                "comparison_participants": ["Rohit Sharma", "Virat Kohli"],
                "comparison_metrics": ["batting_strike_rate", "runs_scored"],
                "filters": {"phase": "death"},
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] == "supported"
    assert payload["query_response"]["interpretation"]["filters"]["venue"] == (
        "M Chinnaswamy Stadium, Bengaluru"
    )


@pytest.mark.parametrize(
    "state",
    [
        {
            "players": ["Virat Kohli"],
            "operation": "aggregate",
            "metric": "batting_strike_rate",
            "group_by": [],
            "filters": {"batter": "Virat Kohli", "phase": "death"},
        },
        {
            "players": ["Virat Kohli", "Mitchell Starc"],
            "operation": "matchup",
            "metric": "batting_strike_rate",
            "group_by": ["batter", "bowler"],
            "filters": {
                "batter": "Virat Kohli",
                "bowler": "Mitchell Starc",
                "phase": "death",
            },
        },
        {
            "players": ["Virat Kohli"],
            "operation": "aggregate",
            "metric": "runs_scored",
            "group_by": ["year"],
            "filters": {"batter": "Virat Kohli"},
        },
    ],
)
def test_same_stadium_aliases_work_for_aggregate_matchup_and_trend_follow_ups(
    client: TestClient,
    state: dict[str, object],
) -> None:
    response = client.post(
        "/api/chat",
        json={
            "message": "What about at chinnaswamy?",
            "history": [],
            "conversation_state": state,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] != "unsupported"
    assert payload["query_response"]["interpretation"]["filters"]["venue"] == (
        "M Chinnaswamy Stadium, Bengaluru"
    )


def test_both_resolves_every_pending_venue_choice_without_losing_context(
    client: TestClient,
) -> None:
    state = {
        "players": ["Rohit Sharma", "Virat Kohli"],
        "operation": "player_compare",
        "metric": "batting_strike_rate",
        "group_by": ["batter"],
        "comparison_participants": ["Rohit Sharma", "Virat Kohli"],
        "comparison_metrics": ["batting_strike_rate", "runs_scored"],
        "filters": {"phase": "death"},
    }
    clarification = client.post(
        "/api/chat",
        json={
            "message": "What about at Eden Gardens?",
            "history": [],
            "conversation_state": state,
        },
    )
    clarification_payload = clarification.json()
    assert clarification_payload["mode"] == "clarification"
    assert clarification_payload["conversation_state"]["pending_clarification"] == {
        "kind": "venue",
        "original_message": "What about at Eden Gardens?",
        "options": [
            "Eden Gardens, Kolkata",
            "Eden Park, Auckland",
            "Sophia Gardens, Cardiff",
        ],
    }

    resolved = client.post(
        "/api/chat",
        json={
            "message": "both",
            "history": [],
            "conversation_state": clarification_payload["conversation_state"],
        },
    )

    assert resolved.status_code == 200
    payload = resolved.json()
    assert payload["mode"] == "analysis"
    assert payload["query_response"]["status"] == "supported"
    assert payload["query_response"]["interpretation"]["filters"]["venues"] == [
        "Eden Gardens, Kolkata",
        "Eden Park, Auckland",
        "Sophia Gardens, Cardiff",
    ]
    assert payload["conversation_state"]["pending_clarification"] is None


@pytest.mark.parametrize(
    ("selection", "expected_venue"),
    [
        ("first", "Eden Gardens, Kolkata"),
        ("2", "Eden Park, Auckland"),
        ("option 3", "Sophia Gardens, Cardiff"),
        ("Auckland", "Eden Park, Auckland"),
        ("What about at Eden Gardens, Kolkata?", "Eden Gardens, Kolkata"),
    ],
)
def test_pending_venue_choice_accepts_ordinals_numbers_names_and_button_messages(
    client: TestClient,
    selection: str,
    expected_venue: str,
) -> None:
    state = {
        "players": ["Rohit Sharma", "Virat Kohli"],
        "operation": "player_compare",
        "metric": "batting_strike_rate",
        "group_by": ["batter"],
        "comparison_participants": ["Rohit Sharma", "Virat Kohli"],
        "comparison_metrics": ["batting_strike_rate", "runs_scored"],
        "filters": {"phase": "death"},
    }
    clarification = client.post(
        "/api/chat",
        json={
            "message": "What about at Eden Gardens?",
            "history": [],
            "conversation_state": state,
        },
    ).json()

    resolved = client.post(
        "/api/chat",
        json={
            "message": selection,
            "history": [],
            "conversation_state": clarification["conversation_state"],
        },
    ).json()

    assert resolved["mode"] == "analysis"
    assert resolved["query_response"]["status"] != "unsupported"
    assert resolved["query_response"]["interpretation"]["filters"]["venue"] == expected_venue
    assert resolved["conversation_state"]["comparison_participants"] == [
        "Rohit Sharma",
        "Virat Kohli",
    ]


def test_unrecognized_venue_clarification_reply_keeps_choices_open(
    client: TestClient,
) -> None:
    state = {
        "players": ["Rohit Sharma", "Virat Kohli"],
        "operation": "player_compare",
        "metric": "batting_strike_rate",
        "group_by": ["batter"],
        "comparison_participants": ["Rohit Sharma", "Virat Kohli"],
        "comparison_metrics": ["batting_strike_rate", "runs_scored"],
        "filters": {"phase": "death"},
    }
    clarification = client.post(
        "/api/chat",
        json={
            "message": "What about at Eden Gardens?",
            "history": [],
            "conversation_state": state,
        },
    ).json()

    unresolved = client.post(
        "/api/chat",
        json={
            "message": "somewhere else",
            "history": [],
            "conversation_state": clarification["conversation_state"],
        },
    ).json()

    assert unresolved["mode"] == "clarification"
    assert unresolved["message"] == "Please choose one or more of these ODI venues."
    assert unresolved["conversation_state"] == clarification["conversation_state"]
    assert [option["label"] for option in unresolved["clarification_options"]] == [
        "Eden Gardens, Kolkata",
        "Eden Park, Auckland",
        "Sophia Gardens, Cardiff",
    ]


def test_pending_venue_choice_accepts_a_common_venue_abbreviation(
    client: TestClient,
) -> None:
    state = {
        "players": ["Rohit Sharma", "Virat Kohli"],
        "operation": "player_compare",
        "metric": "batting_strike_rate",
        "group_by": ["batter"],
        "comparison_participants": ["Rohit Sharma", "Virat Kohli"],
        "comparison_metrics": ["batting_strike_rate", "runs_scored"],
        "filters": {"phase": "death"},
    }
    clarification = client.post(
        "/api/chat",
        json={
            "message": "What about in Melbourne?",
            "history": [],
            "conversation_state": state,
        },
    ).json()

    resolved = client.post(
        "/api/chat",
        json={
            "message": "MCG",
            "history": [],
            "conversation_state": clarification["conversation_state"],
        },
    ).json()

    assert resolved["mode"] == "analysis"
    assert resolved["query_response"]["status"] != "unsupported"
    assert resolved["query_response"]["interpretation"]["filters"]["venue"] == (
        "Melbourne Cricket Ground"
    )


def test_comparison_follow_up_replaces_time_scope_and_preserves_participants(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Compare Virat Kohli and Rohit Sharma in death overs.",
            "history": [],
        },
    )
    first_payload = first.json()
    original_state = first_payload["conversation_state"]
    assert original_state is not None
    assert original_state["version"] == 1
    assert original_state["canonical_meaning"]["version"] == 1
    assert original_state["canonical_meaning"]["meaning"]["family"] == "comparison"

    second = client.post(
        "/api/chat",
        json={
            "message": "Since 2020?",
            "history": [],
            "conversation_state": original_state,
        },
    )

    assert second.status_code == 200
    filters = second.json()["query_response"]["interpretation"]["filters"]
    assert filters["compare_players"] == ["Rohit Sharma", "Virat Kohli"]
    assert set(filters["comparison_metrics"]) == set(original_state["comparison_metrics"])
    assert filters["phase"] == "death"
    assert filters["years"] == [2020]
    assert filters["year_mode"] == "after"


def test_comparison_follow_up_replaces_style_and_preserves_participants(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Compare Virat Kohli and Rohit Sharma against spin.",
            "history": [],
        },
    )
    first_payload = first.json()
    original_state = first_payload["conversation_state"]
    assert original_state is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "Leg-spin?",
            "history": [],
            "conversation_state": original_state,
        },
    )

    assert second.status_code == 200
    filters = second.json()["query_response"]["interpretation"]["filters"]
    assert filters["compare_players"] == ["Rohit Sharma", "Virat Kohli"]
    assert set(filters["comparison_metrics"]) == set(original_state["comparison_metrics"])
    assert filters["bowling_style"] == "leg_spin"


def test_matchup_follow_up_replaces_phase_and_preserves_structured_matchup(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "How did Steve Smith perform against Jasprit Bumrah?",
            "history": [],
        },
    )
    assert first.status_code == 200
    first_payload = first.json()
    assert first_payload["query_response"]["status"] == "supported"
    assert first_payload["conversation_state"] is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "And in death overs?",
            "history": [],
            "conversation_state": first_payload["conversation_state"],
        },
    )

    assert second.status_code == 200
    payload = second.json()
    filters = payload["query_response"]["interpretation"]["filters"]
    assert filters["batter"] == "Steven Smith"
    assert filters["bowler"] == "Jasprit Bumrah"
    assert filters["phase"] == "death"
    assert filters["semantic_operation"] == "matchup"
    assert filters["semantic_metric"] == first_payload["conversation_state"]["metric"]


def test_trend_follow_up_replaces_metric_and_window_but_preserves_player_role(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Mitchell Starc death-over economy trend after 2018",
            "history": [],
        },
    )
    assert first.status_code == 200
    first_payload = first.json()
    assert first_payload["query_response"]["status"] == "supported"
    assert first_payload["conversation_state"] is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "What about wickets after 2020?",
            "history": [],
            "conversation_state": first_payload["conversation_state"],
        },
    )

    assert second.status_code == 200
    payload = second.json()
    filters = payload["query_response"]["interpretation"]["filters"]
    assert filters["bowler"] == "Mitchell Starc"
    assert filters["phase"] == "death"
    assert filters["years"] == [2020]
    assert filters["year_mode"] == "after"
    assert filters["semantic_metric"] == "wickets_taken"
    assert filters["semantic_group_by"] == ["year"]


def test_ambiguous_follow_up_clarifies_without_mutating_structured_state(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "What is Virat Kohli's batting strike rate in death overs?",
            "history": [],
        },
    )
    assert first.status_code == 200
    first_payload = first.json()
    original_state = first_payload["conversation_state"]
    assert original_state is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "What about strike rate?",
            "history": [],
            "conversation_state": original_state,
        },
    )

    assert second.status_code == 200
    payload = second.json()
    assert payload["mode"] == "clarification"
    assert payload["conversation_state"]["pending_clarification"] == {
        "kind": "metric",
        "original_message": "What about strike rate?",
        "options": ["Batting strike rate", "Bowling strike rate"],
    }
    assert [option["label"] for option in payload["clarification_options"]] == [
        "Batting strike rate",
        "Bowling strike rate",
    ]

    resolved = client.post(
        "/api/chat",
        json={
            "message": "batting",
            "history": [],
            "conversation_state": payload["conversation_state"],
        },
    ).json()
    assert resolved["mode"] == "analysis"
    assert resolved["query_response"]["status"] == "supported"
    assert resolved["query_response"]["interpretation"]["filters"]["phase"] == "death"
    assert resolved["query_response"]["interpretation"]["filters"]["batter"] == "Virat Kohli"


def test_non_analytical_turn_does_not_break_the_next_structured_follow_up(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "What is Virat Kohli's batting strike rate in death overs?",
            "history": [],
        },
    )
    first_payload = first.json()
    original_state = first_payload["conversation_state"]
    assert original_state is not None

    unrelated = client.post(
        "/api/chat",
        json={
            "message": "Teach me how to judge spin weakness.",
            "history": [],
            "conversation_state": original_state,
        },
    )
    assert unrelated.status_code == 200
    unrelated_payload = unrelated.json()
    assert unrelated_payload["conversation_state"] == original_state

    follow_up = client.post(
        "/api/chat",
        json={
            "message": "Powerplay?",
            "history": [],
            "conversation_state": unrelated_payload["conversation_state"],
        },
    )

    assert follow_up.status_code == 200
    filters = follow_up.json()["query_response"]["interpretation"]["filters"]
    assert filters["batter"] == "Virat Kohli"
    assert filters["phase"] == "powerplay"
    assert filters["semantic_metric"] == "batting_strike_rate"


def test_new_bowling_question_after_batting_answer_does_not_invent_venues(client: TestClient) -> None:
    first = client.post("/api/chat", json={"message": "How many ODI runs has Virat Kohli scored?"}).json()
    assert first["query_response"]["status"] == "supported"

    response = client.post(
        "/api/chat",
        json={
            "message": "Show Jasprit Bumrah's ODI bowling economy by phase.",
            "conversation_state": first["conversation_state"],
        },
    )
    assert response.status_code == 200
    follow_up = response.json()
    assert follow_up["query_response"]["status"] == "supported"
    assert not follow_up["clarification_options"]
    assert follow_up["query_response"]["interpretation"]["filters"]["bowler"] == "Jasprit Bumrah"


def test_ambiguous_venue_follow_up_offers_choices_without_mutating_state(
    client: TestClient,
) -> None:
    first = client.post(
        "/api/chat",
        json={
            "message": "Compare Virat Kohli and Rohit Sharma by runs scored.",
            "history": [],
        },
    )
    first_payload = first.json()
    original_state = first_payload["conversation_state"]
    assert original_state is not None

    second = client.post(
        "/api/chat",
        json={
            "message": "What about in Melbourne?",
            "history": [],
            "conversation_state": original_state,
        },
    )

    assert second.status_code == 200
    payload = second.json()
    assert payload["mode"] == "clarification"
    clarification_state = payload["conversation_state"]
    assert clarification_state["pending_clarification"] == {
        "kind": "venue",
        "original_message": "What about in Melbourne?",
        "options": [
            "Marvel Stadium, Melbourne",
            "Melbourne Cricket Ground",
        ],
    }
    assert {
        **clarification_state,
        "pending_clarification": None,
    } == original_state
    assert [option["label"] for option in payload["clarification_options"]] == [
        "Marvel Stadium, Melbourne",
        "Melbourne Cricket Ground",
    ]

    clarified = client.post(
        "/api/chat",
        json={
            "message": payload["clarification_options"][1]["message"],
            "history": [],
            "conversation_state": payload["conversation_state"],
        },
    )
    clarified_filters = clarified.json()["query_response"]["interpretation"]["filters"]
    assert clarified_filters["compare_players"] == ["Rohit Sharma", "Virat Kohli"]
    assert clarified_filters["venue"] == "Melbourne Cricket Ground"


@pytest.mark.parametrize('historical,current', [
    ('Feroz Shah Kotla, Delhi', 'Arun Jaitley Stadium, Delhi'),
    ('The Rose Bowl, Southampton', 'Utilita Bowl, Southampton'),
    ('Sardar Patel Stadium, Motera, Ahmedabad', 'Narendra Modi Stadium, Ahmedabad'),
])
def test_current_and_historical_chat_filters_return_identical_evidence(client, historical, current):
    results = []
    for name in (historical, current):
        payload = client.post('/api/chat', json={
            'message': f'How many runs did Virat Kohli score at {name}?', 'history': [],
        }).json()
        result = payload['query_response']
        assert result['status'] == 'supported'
        assert result['interpretation']['filters']['venue'] == current
        results.append(result['tables'][0]['rows'])
    assert results[0] == results[1]


def test_old_conversation_state_with_overlapping_historical_venue_filters_is_accepted(client):
    base = {
        'players': ['Virat Kohli'], 'operation': 'aggregate', 'metric': 'runs_scored',
        'group_by': ['batter'], 'filters': {'batter': 'Virat Kohli'},
    }
    results = []
    for filters in (
        {'venue': 'M Chinnaswamy Stadium, Bangalore'},
        {'venue': 'M Chinnaswamy Stadium, Bengaluru'},
        {'venues': ['M Chinnaswamy Stadium, Bangalore', 'M Chinnaswamy Stadium, Bengaluru']},
    ):
        state = {**base, 'filters': {**base['filters'], **filters}}
        payload = client.post('/api/chat', json={
            'message': 'What about in 2020?', 'history': [], 'conversation_state': state,
        }).json()
        assert payload['query_response']['status'] == 'supported'
        results.append(payload['query_response']['tables'][0]['rows'])
    assert results[0] == results[1] == results[2]
