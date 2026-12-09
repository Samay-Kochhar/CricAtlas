import duckdb

from ingestion.app.multiformat.align import Ball, align_innings, align_sequences, name_key
from ingestion.app.multiformat.commentary import parse
from ingestion.app.multiformat.cricsheet import classify_format, parse_match
from ingestion.app.multiformat.publish import build_shared_odi_tables


def ball(key, over, batter="A Batter", bowler="B Bowler", runs=0, extras=0, wide=False, noball=False, wicket=False):
    return Ball(key, over, name_key(batter), name_key(bowler), runs, extras, wide, noball, wicket)


def test_name_key_folds_initials_accents_and_hyphens() -> None:
    assert name_key("V Kohli") == ("kohli", "v")
    assert name_key("Virat Kohli") == ("kohli", "v")
    assert name_key("Naveen-ul-Haq") == name_key("Naveen ul-Haq") == ("haq", "n")
    assert name_key("Pathum Nissanka")[0] == name_key("P Nissanka")[0]
    assert name_key(None) is None


def test_alignment_skips_a_ball_missing_from_the_source() -> None:
    cs = [ball(1, 0, runs=0), ball(2, 0, runs=4), ball(3, 0, runs=1), ball(4, 0, runs=0)]
    src = [ball(11, 0, runs=0), ball(13, 0, runs=1), ball(14, 0, runs=0)]  # the four is missing
    pairs = align_sequences(src, cs)
    assert [(src[i].key, cs[j].key) for i, j, _ in pairs] == [(11, 1), (13, 3), (14, 4)]


def test_alignment_rejects_a_different_bowler() -> None:
    cs = [ball(1, 0, bowler="JJ Bumrah")]
    src = [ball(1, 0, bowler="Mitchell Starc")]
    assert align_sequences(src, cs) == []


def test_unknown_runs_are_neutral_not_a_mismatch() -> None:
    cs = [ball(1, 0, runs=4)]
    src = [Ball(1, 0, name_key("A Batter"), name_key("B Bowler"), None, None, False, False, False)]
    assert len(align_sequences(src, cs)) == 1


def test_innings_alignment_detects_shifted_over_numbers() -> None:
    # odata's older fixtures number overs from 0; after the usual 1-based shift
    # their over k lands on Cricsheet over k + 1.
    cs = [ball(o * 10 + b, o, bowler=f"Bowler{'AB'[o % 2]}", runs=b % 3) for o in range(4) for b in range(6)]
    src = [ball(o * 10 + b, o - 1, bowler=f"Bowler{'AB'[o % 2]}", runs=b % 3) for o in range(1, 4) for b in range(6)]
    result = align_innings(src, cs)
    assert len(result.pairs) == 18
    assert all(s == c for s, c, _ in result.pairs)


def test_commentary_parser_reads_names_runs_length_line_footwork() -> None:
    p = parse(
        "FOUR! Blessing Muzarabani to Kusal Perera. Back of a length, outside off stump on the front foot "
        "pulling, well timed in the air under control past deep mid wicket for 4 runs."
    )
    assert (p.bowler, p.batter, p.runs) == ("Blessing Muzarabani", "Kusal Perera", 4)
    assert (p.length, p.line, p.footwork) == ("BackOfALength", "OutsideOff", "FrontFoot")


def test_commentary_parser_handles_wides_and_dismissal_prefixes() -> None:
    wide = parse("Wide Kagiso Rabada to Virat Kohli. Short, outside off stump down the track Leave, Left for 1 run.")
    assert wide.is_wide and wide.bowler == "Kagiso Rabada" and wide.runs == 1
    out = parse("OUT! Caught. Akeal Hosein to Hassan Nawaz. Arm length ball, wide outside off stump on the back foot cutting, caught by Charles.")
    assert (out.bowler, out.batter, out.length, out.line) == ("Akeal Hosein", "Hassan Nawaz", "LengthBall", "Wide")


def test_commentary_parser_refuses_free_text_without_names() -> None:
    assert parse("Round the wicket. Full, middle stump, front foot, worked along the ground to Imam-ul-Haq at square leg. 1 run.") is None


def test_classify_format() -> None:
    assert classify_format("T20", "international", 6, "ICC Men's T20 World Cup") == "T20I"
    assert classify_format("T20", "club", 6, "Indian Premier League") == "T20 domestic"
    assert classify_format("T20", "club", 5, "The Hundred Men's Competition") == "The Hundred"
    assert classify_format("MDM", "club", 6, "County Championship") == "First-class domestic"
    assert classify_format("ODM", "club", 6, "Royal London One-Day Cup") == "List A domestic"


def test_parse_match_counts_legal_balls_and_bowler_wickets() -> None:
    payload = {
        "meta": {"data_version": "1.1.0", "revision": 1},
        "info": {
            "match_type": "T20", "gender": "male", "team_type": "international", "balls_per_over": 6,
            "dates": ["2024-06-29"], "teams": ["India", "South Africa"], "event": {"name": "World Cup"},
            "registry": {"people": {"A": "id-a", "B": "id-b", "C": "id-c"}},
            "players": {"India": ["A", "C"], "South Africa": ["B"]},
            "outcome": {"winner": "India", "by": {"runs": 7}}, "toss": {"winner": "India", "decision": "bat"},
            "venue": "Kensington Oval",
        },
        "innings": [{
            "team": "India",
            "overs": [{"over": 0, "deliveries": [
                {"batter": "A", "bowler": "B", "non_striker": "C", "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}},
                {"batter": "A", "bowler": "B", "non_striker": "C", "runs": {"batter": 4, "extras": 0, "total": 4}},
                {"batter": "A", "bowler": "B", "non_striker": "C", "runs": {"batter": 0, "extras": 0, "total": 0},
                 "wickets": [{"kind": "run out", "player_out": "C"}]},
            ]}],
        }],
    }
    match, players, deliveries = parse_match("1", payload)
    assert match["format"] == "T20I" and match["win_by_runs"] == 7
    assert len(players) == 3 and players[0]["player_id"] == "id-a"
    assert [d["legal_ball_in_over"] for d in deliveries] == [0, 1, 2]
    assert deliveries[2]["player_out_id"] == "id-c"
    assert deliveries[2]["is_bowler_wicket"] is False  # run outs are not the bowler's


def test_nepal_usa_league_two_match_counts_as_an_odi() -> None:
    payload = {
        "info": {
            "match_type": "ODM",
            "gender": "male",
            "team_type": "international",
            "balls_per_over": 6,
            "dates": ["2024-10-27"],
            "teams": ["Nepal", "United States of America"],
            "event": {"name": "ICC Men's Cricket World Cup League 2"},
        },
        "innings": [],
    }

    match, _, _ = parse_match("1450703", payload)
    assert match["format"] == "ODI"
    assert match["match_type"] == "ODM"


def test_historical_player_is_searchable_without_a_register_entry(tmp_path) -> None:
    from backend.app.multiformat.service import MultiFormatService
    from ingestion.app.multiformat.publish_sql import HISTORICAL_PLAYERS_SQL

    path = tmp_path / "records.duckdb"
    with duckdb.connect() as db:
        db.execute(f"ATTACH '{path}' AS out")
        db.execute("""
            CREATE SCHEMA out.analytics;
            CREATE TABLE out.analytics.players (
                player_id VARCHAR, name VARCHAR, unique_name VARCHAR, cricinfo_id VARCHAR,
                batting_hand VARCHAR, batting_hand_source VARCHAR, bowling_style_code VARCHAR,
                bowling_arm VARCHAR, bowling_style_group VARCHAR, bowling_style_source VARCHAR
            );
            CREATE TABLE espn_bat AS SELECT '24298' AS cricinfo_id, 'RHB' AS bat_hand;
            CREATE TABLE espn_bowl AS SELECT 'another' AS cricinfo_id, 'OB' AS bowl_style;
            CREATE MACRO style_hand(style) AS NULL::VARCHAR;
            CREATE MACRO espn_style_group(style) AS NULL::VARCHAR;
            CREATE TABLE backbone AS SELECT 'espn' AS score_source, '24298' AS batter_id,
                'Ryan Haire' AS batter, NULL::VARCHAR AS bowler_id, NULL::VARCHAR AS bowler,
                NULL::VARCHAR AS player_out_id, NULL::VARCHAR AS player_out;
            CREATE TABLE out.analytics.player_match_counts AS SELECT '24298' AS player_id, 1 AS matches;
        """)
        db.execute(HISTORICAL_PLAYERS_SQL)
        db.execute(HISTORICAL_PLAYERS_SQL)

    search = MultiFormatService(path).search_players("Ryan Haire")
    assert [(row["player_id"], row["batting_hand"], row["matches"]) for row in search] == [("24298", "RHB", 1)]


def test_shared_odi_reader_uses_player_ids_and_preserves_delivery_events() -> None:
    with duckdb.connect() as db:
        db.execute("""
            CREATE SCHEMA analytics;
            CREATE TABLE analytics.matches (
                match_id VARCHAR, balls_per_over INTEGER, scheduled_overs INTEGER,
                winner VARCHAR, toss_winner VARCHAR, method VARCHAR, result VARCHAR
            );
            INSERT INTO analytics.matches VALUES ('match', 6, 50, 'India', 'India', NULL, NULL);
            CREATE TABLE analytics.players (player_id VARCHAR, cricinfo_id VARCHAR, unique_name VARCHAR);
            INSERT INTO analytics.players VALUES ('kohli', '253802', 'V Kohli'), ('bowler', '2', 'Bowler');
            CREATE TABLE analytics.odi_player_display_names (player_id VARCHAR, name VARCHAR);
            INSERT INTO analytics.odi_player_display_names VALUES ('kohli', 'Virat Kohli');
            CREATE TABLE analytics.odi_match_lighting (
                match_id VARCHAR, daynight VARCHAR, country VARCHAR, gmt_offset VARCHAR,
                ground VARCHAR, competition VARCHAR
            );
            INSERT INTO analytics.odi_match_lighting VALUES ('match', 'day/night match', 'India', NULL, NULL, 'World Cup 2023');
            CREATE TABLE analytics.deliveries AS
            SELECT 'match' AS match_id, 'ODI' AS format, gender, is_super_over,
                   2 AS innings_no, 'India' AS batting_team, 'Australia' AS bowling_team,
                   'kohli' AS batter_id, 'bowler' AS bowler_id, NULL::VARCHAR AS player_out_id,
                   NULL::VARCHAR AS player_out2_id, NULL::VARCHAR AS player_out2,
                   225.0 AS historical_predicted_score, 45.0 AS historical_win_probability,
                   'V Kohli' AS batter, 'Bowler' AS bowler, 0 AS over_no, sequence AS delivery_in_over,
                   sequence AS innings_delivery_seq, wides = 0 AND noballs = 0 AS is_legal,
                   runs_batter, wides, noballs, 0 AS byes, 0 AS legbyes, 0 AS penalty,
                   runs_batter + wides + noballs AS runs_total, FALSE AS is_wicket,
                   FALSE AS is_bowler_wicket, NULL::VARCHAR AS wicket_kind, NULL::VARCHAR AS wicket2_kind,
                   sequence = 4 AS non_boundary, 225 AS target_runs, 50.0::FLOAT AS target_overs,
                   DATE '2024-01-01' AS match_date, 2024 AS year, 'Lord''s' AS venue, 'London' AS city,
                   'World Cup' AS competition,
                   'RHB' AS batter_hand, 'RF' AS bowler_style_code, 'pace bowler' AS bowler_kind,
                   1 AS wagon_x, 2 AS wagon_y, 3 AS wagon_zone, 'ON_THE_STUMPS' AS line,
                   'FULL' AS length, 'DRIVE' AS shot, TRUE AS in_control
            FROM (VALUES
                (1, 0, 1, 0, 'male', FALSE),
                (2, 4, 0, 1, 'male', FALSE),
                (3, 0, 0, 0, 'male', FALSE),
                (4, 6, 0, 0, 'male', FALSE),
                (5, 4, 0, 0, 'female', FALSE),
                (6, 6, 0, 0, 'male', TRUE)
            ) AS inputs (sequence, runs_batter, wides, noballs, gender, is_super_over);
        """)

        build_shared_odi_tables(db)

        rows = db.execute("""
            SELECT bat, ballfaced, score, inns_runs, inns_balls, inns_balls_rem,
                   target, country, daynight
            FROM analytics.deliveries_v1 ORDER BY ball_id
        """).fetchall()
        assert rows == [
            ("Virat Kohli", "0", "1", "1", "0", "300", "225", "India", "day/night match"),
            ("Virat Kohli", "1", "5", "6", "0", "300", "225", "India", "day/night match"),
            ("Virat Kohli", "1", "0", "6", "1", "299", "225", "India", "day/night match"),
            ("Virat Kohli", "1", "6", "12", "2", "298", "225", "India", "day/night match"),
        ]
        assert db.execute("SELECT DISTINCT ground FROM analytics.deliveries_v1").fetchall() == [
            ("Lord's, London",)
        ]
        assert db.execute("SELECT DISTINCT competition FROM analytics.deliveries_v1").fetchall() == [
            ("World Cup 2023",)
        ]
        assert db.execute("SELECT outcome, predscore, wprob FROM analytics.deliveries_v1 WHERE ball_id = '0.04'").fetchone() == (
            "run", "225.0", "45.0"
        )
        assert db.execute('SELECT DISTINCT "out", bat_out FROM analytics.deliveries_v1').fetchall() == [
            ("False", "True"),
        ]
        assert db.execute("SELECT fours, sixes FROM analytics.player_year_batting").fetchone() == (1, 0)
