from pathlib import Path

import pytest

from backend.app.multiformat.chat import MultiFormatChat, detect_scope
from backend.app.multiformat.service import MultiFormatService
from backend.app.services.chat_service import ChatService
from tests.backend.multiformat_fixture import build_fixture_db


@pytest.fixture()
def chat(tmp_path: Path) -> MultiFormatChat:
    return MultiFormatChat(MultiFormatService(build_fixture_db(tmp_path)))


@pytest.mark.parametrize(
    "question",
    [
        "What is Virat Kohli's strike rate?",
        "Kohli's ODI record in the World Cup",
        "Best economy in death overs",
        "How many runs did Rohit score in 2023?",
    ],
)
def test_odi_and_unscoped_questions_stay_on_the_odi_path(question) -> None:
    assert detect_scope(question) is None


def test_scope_detection() -> None:
    ipl = detect_scope("Kohli IPL runs since 2020")
    assert ipl.flt.competition == "Indian Premier League" and ipl.flt.year_from == 2020 and ipl.flt.gender == "male"
    assert detect_scope("Joe Root's Test average").flt.format == "Test"
    assert detect_scope("Root's test cricket average").flt.format == "Test"
    women = detect_scope("women's T20I strike rate")
    assert women.flt.format == "T20I" and women.flt.gender == "female" and women.gender_stated
    assert detect_scope("MS Dhoni IPL 2023 runs").flt.year_to == 2023
    assert detect_scope("T20 strike rate").flt.formats == ("T20I", "T20 domestic")


def test_player_stats_answer(chat) -> None:
    answer = chat.answer("How many runs did Alpha Batter score in the IPL?")
    table = answer.query_response.tables[0]
    row = dict(zip(table.columns, table.rows[0]))
    assert row["runs"] == 10 and row["balls"] == 3 and row["strike_rate"] == 333.33
    assert answer.query_response.interpretation.entities == ["A Batter"]


def test_line_length_answer_states_the_limit(chat) -> None:
    answer = chat.answer("How does A Batter bat against short balls in the IPL?")
    # A short-ball request must never show full-length statistics as a substitute.
    assert not answer.query_response.tables
    assert "No length data in this selected sample" in answer.message
    assert any("2 of 4" in n.detail and "50.0%" in n.detail for n in answer.query_response.evidence_notes)
    assert "starts in 2020" in answer.message


def test_line_length_without_data_returns_the_limitation(chat) -> None:
    answer = chat.answer("A Batter women's T20I batting by length")
    assert "not recorded for any of these" in answer.message
    assert not answer.query_response.tables
    assert answer.plan["scopes"][0]["gender"] == "female"


def test_ranking_uses_the_minimum_sample(chat) -> None:
    # the fixture batter has only 3 balls, below the 60-ball ranking minimum
    assert "No batting rankings" in chat.answer("Which batter has the best strike rate in the IPL?").message


def test_coverage_question(chat) -> None:
    answer = chat.answer("What line and length data do you have for the IPL?")
    table = answer.query_response.tables[0]
    records = [dict(zip(table.columns, row)) for row in table.rows]
    assert {r["year"] for r in records} == {2018, 2020}
    assert all(r["competition"] == "Indian Premier League" for r in records)
    assert next(r for r in records if r["year"] == 2020)["first_length"] == "2020-05-01"


class _NoOdi:
    def __call__(self, *_args, **_kwargs):
        raise AssertionError("IPL questions must not reach the ODI handler")


class _OfflineGemini:
    def is_configured(self) -> bool:
        return False


def test_chat_service_routes_named_formats_and_leaves_odi_alone(chat) -> None:
    service = ChatService(repository=None, query_handler=_NoOdi(), gemini_client=_OfflineGemini(), multiformat=chat)
    reply = service.reply("How many runs did A Batter score in the IPL?", [])
    assert reply.mode == "conversation" and reply.activity_trace == ["Multi-format database"]
    assert reply.query_response is not None
    assert reply.query_response.tables
    assert reply.query_response.evidence_notes[-1].title == "Afghanistan coverage"
    assert chat.answer("What is A Batter's ODI strike rate?") is None


def test_every_named_format_is_kept(chat) -> None:
    read = chat.planner.read
    assert {s.label for s in read("A Batter runs in T20Is and the IPL").scopes} == {"IPL", "T20Is"}
    assert {s.label for s in read("A Batter runs in the IPL and The Hundred").scopes} == {"IPL", "The Hundred"}
    assert {s.label for s in read("A Batter runs in T20 and IPL both").scopes} == {"IPL", "T20 cricket"}
    # "a hundred" is a century, not The Hundred.
    assert [s.label for s in read("Who scored a hundred in the IPL").scopes] == ["IPL"]
    assert [s.label for s in read("A Batter runs across all formats").scopes] == ["all formats"]


def test_several_formats_and_plurals_are_accounted_for(chat) -> None:
    from backend.app.multiformat.self_check import unmatched_words

    for question in ("A Batter runs in T20Is and the IPL both", "A Batter runs in T20s",
                     "A Batter runs across all formats", "A Batter runs in the IPL and T20Is combined"):
        plan = chat.planner.read(question)
        assert unmatched_words(question, plan, chat.planner.names) == [], question


REAL_DB = Path(__file__).resolve().parents[2] / "data" / "cricket_all.duckdb"


@pytest.mark.skipif(not REAL_DB.exists(), reason="the all-format records are not on this computer")
@pytest.mark.parametrize(("division", "competition", "gender", "player", "runs"), [
    ("men's", "ICC Men's T20 World Cup", "male", "Rahmanullah Gurbaz", 281),
    ("women’s", "ICC Women's T20 World Cup", "female", "L Wolvaardt", 223),
])
def test_t20_world_cup_rankings_use_the_named_tournament(division, competition, gender, player, runs):
    question = f"Who scored the most runs in the 2024 {division} T20 World Cup?"
    scope = detect_scope(question)
    assert scope.flt.competition == competition
    assert scope.flt.gender == gender
    answer = MultiFormatChat(MultiFormatService(REAL_DB)).answer(question)
    assert answer.query_response.status.value == "supported", answer.message
    table = answer.query_response.tables[0]
    top = dict(zip(table.columns, table.rows[0]))
    assert top["name"] == player
    assert top["runs"] == runs


@pytest.mark.skipif(not REAL_DB.exists(), reason="the all-format records are not on this computer")
@pytest.mark.parametrize("question", ["Virat Kohli runs in T20Is and the IPL", "Virat Kohli runs across all formats"])
def test_several_formats_get_one_row_each_and_a_combined_total(question) -> None:
    answer = MultiFormatChat(MultiFormatService(REAL_DB)).answer(question)
    assert answer.query_response.status.value == "supported", answer.message
    *parts, total = answer.query_response.tables
    assert "combined total" in total.title and len(total.rows) == 1
    rows = [dict(zip(t.columns, r)) for t in parts for r in t.rows]
    combined = dict(zip(total.columns, total.rows[0]))
    assert len(rows) >= 2
    for field in ("runs", "balls", "matches", "dismissals"):
        assert combined[field] == sum(r[field] for r in rows), field
    assert f"{combined['runs']:,} runs" in answer.message


@pytest.mark.skipif(not REAL_DB.exists(), reason="the all-format records are not on this computer")
def test_two_players_across_formats_each_get_a_combined_total() -> None:
    answer = MultiFormatChat(MultiFormatService(REAL_DB)).answer(
        "compare rohit sharma and quinton de kock on batting strike rate and batting average in T20Is and ipl both."
    )
    titles = [t.title for t in answer.query_response.tables]
    assert sum("combined total" in t for t in titles) == 2, titles
    assert "RG Sharma combined across IPL, T20Is" in answer.message


def test_named_domestic_competition_and_year_do_not_need_a_format(chat):
    import duckdb

    from backend.app.services.chat_service import ChatService

    competition = "Syed Mushtaq Ali Trophy"
    with duckdb.connect(str(chat.service.db_path)) as conn:
        conn.execute("UPDATE analytics.coverage SET competition = ? WHERE format = 'T20 domestic'", [competition])
        conn.execute("UPDATE analytics.deliveries SET competition = ? WHERE format = 'T20 domestic'", [competition])
        conn.execute("""
            CREATE TABLE analytics.matches AS SELECT DISTINCT match_id, competition,
                CASE WHEN match_id = 'm1' THEN 'Plate Group' ELSE 'Elite Group A' END AS event_stage
            FROM analytics.deliveries
        """)
        conn.execute("ALTER TABLE analytics.deliveries ADD COLUMN season VARCHAR")
        conn.execute("UPDATE analytics.deliveries SET season = '2020/21', year = 2021 WHERE match_id = 'm2'")
        conn.execute("UPDATE analytics.deliveries SET season = '2018/19' WHERE match_id = 'm1'")
    chat = MultiFormatChat(chat.service)
    service = ChatService(None, None, None, multiformat=chat, ask_for_format=True)
    reply = service.reply(
        "Give me all the players in the Syed Mushtaq Ali Trophy 2025 who had a strike rate of more than 150, "
        "a batting average of 25, and minimum runs of 150",
        [],
    )
    assert reply.mode != "clarification"
    assert "no match records" in reply.message.lower()
    assert not reply.query_response.tables

    reply = service.reply(
        "Give me all the players in the Syed Mushtaq Ali Trophy 2020 who had a strike rate of more than 250, "
        "a batting average of 3, and minimum runs of 5",
        [],
    )
    assert len(reply.query_response.tables) == 1
    table = reply.query_response.tables[0]
    assert len(table.rows) == 1
    assert table.rows[0][table.columns.index("name")] == "A Batter"
    assert table.rows[0][table.columns.index("runs")] == 6
    assert "runs >= 5" in reply.message

    strict_boundary = service.reply(
        "Give me all the players in the Syed Mushtaq Ali Trophy 2020 who had a strike rate of more than 300, "
        "a batting average of 3, and minimum runs of 5",
        [],
    )
    assert not strict_boundary.query_response.tables
    assert "no players meet" in strict_boundary.message.lower()


def test_complete_scorecards_answer_a_season_without_deliveries(chat, tmp_path):
    import csv

    import duckdb

    from ingestion.app.multiformat.batting_scorecards import install

    path = chat.service.db_path
    with duckdb.connect(str(path)) as conn:
        conn.execute("""
            INSERT INTO analytics.coverage VALUES ('T20 domestic', 'male', 'Syed Mushtaq Ali Trophy', 1)
        """)
        conn.execute("""
            CREATE TABLE analytics.matches AS SELECT DISTINCT match_id, competition,
                NULL::VARCHAR AS event_stage FROM analytics.deliveries
        """)

    schedule = tmp_path / "schedule.csv"
    scorecards = tmp_path / "scorecards.csv"
    with schedule.open("w") as schedule_file, scorecards.open("w") as scorecard_file:
        schedule_csv = csv.writer(schedule_file)
        batting_csv = csv.writer(scorecard_file)
        schedule_csv.writerow(["id", "date", "result"])
        batting_csv.writerow([
            "competition", "season", "event_id", "match_date", "espn_player_id",
            "player", "innings", "runs", "balls_faced", "outs", "fours", "sixes", "batted", "stage_detail",
        ])
        for match in range(1, 142):
            schedule_csv.writerow([match, "2025-12-01", "Result"])
            batting_csv.writerow(["SMAT", "2025-26", match, "2025-12-01", match,
                                  f"Player {match}", 1, 25, 16, 1, 3, 0, 1,
                                  "Plate Group" if match <= 16 else "Elite, Group A"])
    assert install(path, scorecards, schedule) == 141
    chat = MultiFormatChat(chat.service)
    answer = chat.answer(
        "Give me all the players in the Syed Mushtaq Ali Trophy 2025 who had a strike rate of more than 150, "
        "a batting average of 25, and minimum runs of 25"
    )
    assert len(answer.query_response.tables[0].rows) == 125
    assert "125 completed Elite matches" in answer.message
    for label, count in (("Elite", 125), ("Plate 1", 16)):
        answer = chat.answer(
            f"Give me all the players in the Syed Mushtaq Ali Trophy {label} 2025 "
            "who had a strike rate of more than 150 and minimum runs of 25"
        )
        assert len(answer.query_response.tables[0].rows) == count
    answer = chat.answer("Who scored the most runs in the Syed Mushtaq Ali Trophy 2025 in the powerplay?")
    assert not answer.query_response.tables
    # A filter question lists every player who passes, even without the word "all".
    answer = chat.answer(
        "give me the list of players with strike rate more than 150, batting average more than 20 "
        "and minimum of 25 runs in Syed Mushtaq ali trophy 2025"
    )
    table = answer.query_response.tables[0]
    assert len(table.rows) == 125
    assert table.title.startswith("Players with strike rate > 150, average > 20, runs >= 25 (125)")
    answer = chat.answer(
        "top 5 players in Syed Mushtaq Ali Trophy 2025 with strike rate above 150 and min 25 runs"
    )
    assert len(answer.query_response.tables[0].rows) == 5


@pytest.mark.parametrize(("question", "metric", "operator"), [
    ("a batting average of 25", "average", ">="),
    ("strike rate 150", "strike_rate", ">="),
    ("an economy of 7", "economy", "<="),
    ("average exactly 25", "average", "="),
    ("min 150 runs", "runs", ">="),
])
def test_a_bare_threshold_is_a_limit_not_an_exact_rate(question, metric, operator):
    from backend.app.multiformat.understanding import metric_thresholds

    (_, threshold), = metric_thresholds(question, "batting")
    assert (threshold.metric, threshold.operator) == (metric, operator)
