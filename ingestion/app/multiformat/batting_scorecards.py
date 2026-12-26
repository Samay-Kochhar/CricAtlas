"""Install a complete, verified scorecard season without creating deliveries."""

import argparse
from pathlib import Path

import duckdb


def install(database: Path, scorecards: Path, schedule: Path) -> int:
    with duckdb.connect(str(database)) as conn:
        conn.execute("""
            CREATE TEMP TABLE season_batting AS
            SELECT DISTINCT 'Syed Mushtaq Ali Trophy' AS competition,
                 '2025/26' AS season, event_id AS match_id, match_date,
                CASE WHEN stage_detail = 'Plate Group' THEN 'Plate'
                     WHEN stage_detail LIKE 'Elite,%' OR stage_detail LIKE 'Super League%'
                         OR stage_detail = 'Final' THEN 'Elite' END AS division,
                espn_player_id AS player_id, player AS player_name, innings,
                runs, balls_faced AS balls, outs AS dismissals, fours, sixes
            FROM read_csv_auto(?)
            WHERE competition = 'SMAT' AND season = '2025-26' AND batted = 1
        """, [str(scorecards)])
        conn.execute("""
            CREATE TEMP TABLE season_schedule AS
            SELECT DISTINCT id AS match_id, date AS match_date
            FROM read_csv_auto(?) WHERE result = 'Result'
        """, [str(schedule)])
        difference = conn.execute("""
            WITH observed AS (SELECT DISTINCT match_id, match_date FROM season_batting),
            missing AS (SELECT * FROM season_schedule EXCEPT SELECT * FROM observed),
            extra AS (SELECT * FROM observed EXCEPT SELECT * FROM season_schedule)
            SELECT (SELECT count(*) FROM missing) + (SELECT count(*) FROM extra)
        """).fetchone()[0]
        matches = conn.execute("SELECT count(*) FROM season_schedule").fetchone()[0]
        invalid = conn.execute("""
            SELECT count(*) FROM season_batting
            WHERE match_id IS NULL OR match_date IS NULL OR player_id IS NULL
               OR player_name IS NULL OR division IS NULL OR innings IS NULL
               OR runs IS NULL OR balls IS NULL OR dismissals IS NULL
               OR fours IS NULL OR sixes IS NULL
               OR least(runs, balls, fours, sixes) < 0 OR dismissals NOT IN (0, 1)
        """).fetchone()[0]
        duplicates = conn.execute("""
            SELECT count(*) FROM (
                SELECT match_id, innings, player_id FROM season_batting GROUP BY ALL HAVING count(*) > 1
            )
        """).fetchone()[0]
        plate = conn.execute("SELECT count(DISTINCT match_id) FROM season_batting WHERE division = 'Plate'").fetchone()[0]
        if matches != 141 or plate != 16 or difference or invalid or duplicates:
            raise ValueError(
                f"Expected 141 completed matches, including 16 in Plate. Found {matches} matches, {plate} in Plate, {difference} schedule differences, "
                f"{invalid} invalid rows and {duplicates} conflicting rows."
            )
        conn.execute("BEGIN")
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analytics.reviewed_batting_scorecards AS
                SELECT * FROM season_batting WHERE FALSE
            """)
            conn.execute("ALTER TABLE analytics.reviewed_batting_scorecards ADD COLUMN IF NOT EXISTS division VARCHAR")
            conn.execute("""
                DELETE FROM analytics.reviewed_batting_scorecards
                WHERE competition = 'Syed Mushtaq Ali Trophy' AND season = '2025/26'
            """)
            conn.execute("INSERT INTO analytics.reviewed_batting_scorecards BY NAME SELECT * FROM season_batting")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("scorecards", type=Path)
    parser.add_argument("schedule", type=Path)
    args = parser.parse_args()
    print(f"Installed batting scorecards for {install(args.database, args.scorecards, args.schedule)} matches.")
