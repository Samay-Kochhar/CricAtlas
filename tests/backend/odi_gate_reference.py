"""Independent SQL for the coverage-dependent results in the live ODI gate."""

from backend.app.db.repository import AnalyticsRepository

LEGAL = "wide = '0' AND noball = '0'"


def shared_expected(benchmark):
    from backend.app.config import AppConfig

    repo = AnalyticsRepository(AppConfig.from_env().duckdb_path)
    cases = {case["id"]: case["turns"][-1]["expected"] for case in benchmark["cases"]}

    def set_result(case_id, headers, rows, fragments):
        expected = cases[case_id]
        expected.setdefault("result", {})["rows"] = [dict(zip(headers, row, strict=True)) for row in rows]
        expected["message_contains"] = fragments

    def batting(player, condition="TRUE"):
        return repo._fetchone(
            "SELECT sum(CAST(batruns AS INTEGER)) FILTER (WHERE ballfaced = '1'), "
            "count(*) FILTER (WHERE ballfaced = '1'), count(DISTINCT p_match) "
            "FROM analytics.deliveries_v1 WHERE bat = ? AND " + condition,
            [player],
        )

    for case_id, condition in (
        ("standalone-batting-strike-rate", "team_bowl = 'Australia'"),
        ("contextual-phase-follow-up", "CAST(over AS INTEGER) BETWEEN 41 AND 50"),
    ):
        runs, balls, matches = batting("Virat Kohli", condition)
        rate = round(100 * runs / balls, 2)
        set_result(case_id, ("Batter", "Batting Strike Rate", "Runs Scored", "Balls Faced", "Matches"),
                   [("Virat Kohli", rate, runs, balls, matches)], [str(rate), f"{balls} balls"])

    comparison = [(player, *batting(player)[:2]) for player in ("Virat Kohli", "Rohit Sharma")]
    set_result("player-comparison", ("Player", "Runs Scored", "Balls Faced"), comparison,
               [str(value) for player, runs, _ in comparison for value in (player, runs)])

    yorkers = repo._fetchall(f"""
        SELECT bowl, count(*) FILTER (WHERE {LEGAL} AND length = 'YORKER') AS yorkers,
               count(*) FILTER (WHERE {LEGAL}) AS balls, count(DISTINCT p_match)
        FROM analytics.deliveries_v1 WHERE CAST(over AS INTEGER) BETWEEN 41 AND 50
        GROUP BY bowl ORDER BY yorkers DESC, balls DESC, bowl LIMIT 3
    """)
    name, count, balls, _ = yorkers[0]
    set_result("most-yorkers-ranks-count", ("Bowler", "Yorker Count", "Legal Balls", "Matches"), yorkers,
               [name, str(count), f"{balls} legal balls"])

    for case_id, group, restriction, minimum, direction, limit in (
        ("worst-economy-explicit-limit-and-sample", "bowl", "TRUE", 100, "DESC", 4),
        ("team-economy-against-india", "team_bowl", "team_bat = 'India'", 60, "ASC", 1),
    ):
        economy = repo._fetchall(f"""
            SELECT {group}, round(6.0 * sum(CAST(bowlruns AS INTEGER)) / count(*) FILTER (WHERE {LEGAL}), 2) AS rate,
                   sum(CAST(bowlruns AS INTEGER)), count(*) FILTER (WHERE {LEGAL}) AS balls, count(DISTINCT p_match)
            FROM analytics.deliveries_v1 WHERE {restriction}
            GROUP BY {group} HAVING balls >= ?
            ORDER BY rate {direction}, balls DESC, {group} LIMIT ?
        """, [minimum, limit])
        name, rate, *_ = economy[0]
        team = group == "team_bowl"
        fields = ("Bowling Team" if team else "Bowler", "Economy Rate", "Runs Conceded", "Legal Balls", "Matches")
        sample = "default minimum of 60 legal balls" if team else "minimum sample of 100 legal balls"
        set_result(case_id, fields, economy, [name, str(rate), sample])

    dots, balls = repo._fetchone(f"""
        SELECT count(*) FILTER (WHERE {LEGAL} AND bowlruns = '0'), count(*) FILTER (WHERE {LEGAL})
        FROM analytics.deliveries_v1 WHERE bat = 'Virat Kohli' AND line = 'OUTSIDE_OFFSTUMP'
    """)
    percentage = round(100 * dots / balls, 2)
    set_result("line-breakdown", ("Line", "Bowler Dot Ball Percentage", "Bowler Dot Balls", "Legal Balls"),
               [("outside offstump", percentage, dots, balls)],
               ["outside offstump", f"{percentage}%", f"{balls} legal balls"])

    runs, balls, matches = batting("Virat Kohli", "line = 'OUTSIDE_OFFSTUMP'")
    set_result("named-batter-line-scoring-breakdown", ("Line", "Runs Scored", "Balls Faced", "Matches"),
               [("outside offstump", runs, balls, matches)], ["Virat Kohli", "outside offstump", str(runs), f"{balls} balls"])

    dots, balls, matches = repo._fetchone(f"""
        SELECT count(*) FILTER (WHERE {LEGAL} AND bowlruns = '0'), count(*) FILTER (WHERE {LEGAL}), count(DISTINCT p_match)
        FROM analytics.deliveries_v1 WHERE bowl = 'Jasprit Bumrah' AND length = 'GOOD_LENGTH'
    """)
    set_result("named-bowler-dot-count-by-length", ("Length", "Bowler Dot Balls", "Legal Balls", "Matches"),
               [("good length", dots, balls, matches)], ["Jasprit Bumrah", "good length", str(dots), f"{balls} legal balls"])
