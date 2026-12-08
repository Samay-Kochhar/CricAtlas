"""Write data/cricket_all.duckdb from the work database."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

from ingestion.app.multiformat import orphan_alignment
from ingestion.app.multiformat.publish_sql import BACKBONE_SQL, FINAL_SQL, PLAYERS_SQL

COVERAGE_SQL = """
-- A delivery "has line/length" when either canonical field is present.
CREATE OR REPLACE TABLE out.analytics.coverage AS
SELECT format, gender, competition,
       count(DISTINCT match_id) AS matches,
       min(match_date) AS first_match, max(match_date) AS last_match,
       count(*) AS deliveries,
       count(*) FILTER (length IS NOT NULL OR line IS NOT NULL) AS ll_deliveries,
       round(100.0 * count(*) FILTER (length IS NOT NULL OR line IS NOT NULL) / count(*), 1) AS ll_pct,
       min(match_date) FILTER (length IS NOT NULL OR line IS NOT NULL) AS ll_first_match,
       max(match_date) FILTER (length IS NOT NULL OR line IS NOT NULL) AS ll_last_match,
       count(*) FILTER (line IS NOT NULL) AS line_deliveries,
       count(*) FILTER (shot IS NOT NULL) AS shot_deliveries,
       list(DISTINCT score_source ORDER BY score_source) AS score_sources
FROM out.analytics.deliveries
GROUP BY ALL;

CREATE OR REPLACE TABLE out.analytics.coverage_by_year AS
SELECT format, gender, year,
       count(DISTINCT match_id) AS matches,
       count(*) AS deliveries,
       round(100.0 * count(*) FILTER (length IS NOT NULL) / count(*), 1) AS length_pct,
       round(100.0 * count(*) FILTER (line IS NOT NULL) / count(*), 1) AS line_pct,
       round(100.0 * count(*) FILTER (shot IS NOT NULL) / count(*), 1) AS shot_pct,
       round(100.0 * count(*) FILTER (ll_source = 'espn') / count(*), 1) AS ll_from_espn_pct,
       round(100.0 * count(*) FILTER (ll_source IN ('aucb', 'odata')) / count(*), 1) AS ll_from_aucb_pct
FROM out.analytics.deliveries
GROUP BY ALL;

-- "Regular" coverage of a field starts in the first year where at least 25%
-- of that format's deliveries carry it; isolated earlier balls are ignored.
CREATE OR REPLACE TABLE out.analytics.coverage_summary AS
WITH regular AS (
  SELECT format, gender,
         min(year) FILTER (length_pct >= 25) AS length_regular_from_year,
         max(year) FILTER (length_pct >= 25) AS length_regular_to_year,
         min(year) FILTER (line_pct >= 25) AS line_regular_from_year,
         max(year) FILTER (line_pct >= 25) AS line_regular_to_year
  FROM out.analytics.coverage_by_year GROUP BY ALL
),
base AS (
  SELECT format, gender,
         count(DISTINCT match_id) AS matches,
         min(match_date) AS ball_by_ball_from, max(match_date) AS ball_by_ball_to,
         count(*) AS deliveries,
         min(match_date) FILTER (length IS NOT NULL) AS length_from,
         max(match_date) FILTER (length IS NOT NULL) AS length_to,
         min(match_date) FILTER (line IS NOT NULL) AS line_from,
         max(match_date) FILTER (line IS NOT NULL) AS line_to,
         count(DISTINCT match_id) FILTER (length IS NOT NULL OR line IS NOT NULL) AS matches_with_line_length,
         round(100.0 * count(*) FILTER (length IS NOT NULL OR line IS NOT NULL) / count(*), 1) AS line_length_pct_all_years
  FROM out.analytics.deliveries GROUP BY ALL
)
SELECT b.*, r.length_regular_from_year, r.length_regular_to_year, r.line_regular_from_year, r.line_regular_to_year,
       (SELECT round(100.0 * count(*) FILTER (d.length IS NOT NULL) / count(*), 1) FROM out.analytics.deliveries d
         WHERE d.format = b.format AND d.gender = b.gender
           AND d.year BETWEEN r.length_regular_from_year AND r.length_regular_to_year) AS length_pct_in_period,
       (SELECT round(100.0 * count(*) FILTER (d.line IS NOT NULL) / count(*), 1) FROM out.analytics.deliveries d
         WHERE d.format = b.format AND d.gender = b.gender
           AND d.year BETWEEN r.line_regular_from_year AND r.line_regular_to_year) AS line_pct_in_period
FROM base b LEFT JOIN regular r USING (format, gender);

-- Every way a player is named (Cricsheet register name, unique name, and the
-- alternative names in names.csv such as "Virat Kohli" for "V Kohli"), so
-- questions can use the names people actually type.
CREATE OR REPLACE TABLE out.analytics.player_names AS
SELECT DISTINCT lower(name) AS name_key, name, player_id FROM (
  SELECT name, player_id FROM out.analytics.players
  UNION ALL SELECT unique_name, player_id FROM out.analytics.players
  UNION ALL SELECT name, identifier FROM read_csv('{names}', all_varchar = true, header = true)
) WHERE name IS NOT NULL;

-- Match metadata uses the exact match ID and date. Conflicting values are unknown.
"""

ODI_METADATA_SQL = """
CREATE OR REPLACE TABLE out.analytics.odi_match_lighting AS
WITH historical AS (
    SELECT p_match AS match_id, min(try_cast(date AS DATE)) AS match_date,
           CASE WHEN count(DISTINCT daynight) = 1
                 AND min(daynight) IN ('day match', 'day/night match', 'night match')
                THEN min(daynight) END AS daynight,
           CASE WHEN count(DISTINCT country) = 1 THEN min(country) END AS country,
           CASE WHEN count(DISTINCT gmt_offset) = 1 THEN min(gmt_offset) END AS gmt_offset
    FROM espn_db.analytics.deliveries_v1
    GROUP BY p_match
    HAVING count(DISTINCT try_cast(date AS DATE)) = 1
)
SELECT m.match_id, h.daynight, h.country, h.gmt_offset
FROM out.analytics.matches m
JOIN historical h ON h.match_id = m.match_id AND h.match_date = m.start_date
WHERE m.format = 'ODI' AND m.gender = 'male';

-- The approved ODI pages display full player names. Join those names by the
-- player ID recorded in both sources, never by matching display text.
CREATE OR REPLACE TABLE out.analytics.odi_player_display_names AS
WITH historical_names AS (
    SELECT p_bat AS cricinfo_id, bat AS name FROM espn_db.analytics.deliveries_v1
    UNION ALL
    SELECT p_bowl AS cricinfo_id, bowl AS name FROM espn_db.analytics.deliveries_v1
), counts AS (
    SELECT cricinfo_id, name, count(*) AS observations
    FROM historical_names WHERE nullif(trim(name), '') IS NOT NULL AND cricinfo_id IS NOT NULL
    GROUP BY cricinfo_id, name
)
SELECT p.player_id, c.name
FROM out.analytics.players p JOIN counts c USING (cricinfo_id)
QUALIFY row_number() OVER (PARTITION BY p.player_id ORDER BY c.observations DESC, c.name) = 1;
"""

PLAYER_COUNTS_SQL = """
-- A player can appear in both roles in a match. Count that match once.
CREATE OR REPLACE TABLE out.analytics.player_match_counts AS
SELECT player_id, count(*) AS matches
FROM (
    SELECT batter_id AS player_id, match_id
    FROM out.analytics.deliveries WHERE batter_id IS NOT NULL
    UNION
    SELECT bowler_id AS player_id, match_id
    FROM out.analytics.deliveries WHERE bowler_id IS NOT NULL
)
GROUP BY player_id;

CREATE OR REPLACE TABLE out.analytics.build_info AS
SELECT current_timestamp::TIMESTAMP AS built_at,
       (SELECT max(start_date) FROM cs.matches) AS cricsheet_latest_match,
       (SELECT max(match_date) FROM enrich.balls WHERE src = 'aucb') AS aucb_latest_match,
       (SELECT max(match_date) FROM enrich.balls WHERE src = 'espn') AS espn_latest_match,
       (SELECT count(*) FROM out.analytics.matches) AS matches,
       (SELECT count(*) FROM out.analytics.deliveries) AS deliveries;
"""

VIEWS = {
    "deliveries_test_men": "format = 'Test' AND gender = 'male'",
    "deliveries_odi_men": "format = 'ODI' AND gender = 'male'",
    "deliveries_t20i_men": "format = 'T20I' AND gender = 'male'",
    "deliveries_ipl": "competition = 'Indian Premier League'",
    "deliveries_t20_leagues_men": "format IN ('T20 domestic', 'The Hundred') AND gender = 'male'",
    "deliveries_test_women": "format = 'Test' AND gender = 'female'",
    "deliveries_odi_women": "format = 'ODI' AND gender = 'female'",
    "deliveries_t20i_women": "format = 'T20I' AND gender = 'female'",
    "deliveries_with_line_length": "length IS NOT NULL OR line IS NOT NULL",
}


def build_shared_odi_tables(conn: duckdb.DuckDBPyConnection) -> None:
    sql_dir = Path(__file__).resolve().parents[2] / "sql"
    conn.execute((sql_dir / "shared_odi_projection.sql").read_text(encoding="utf-8"))
    conn.execute((sql_dir / "derived_views.sql").read_text(encoding="utf-8"))
    raw_count, odi_count = conn.execute(
        """
        SELECT (SELECT count(*) FROM analytics.deliveries
                WHERE format = 'ODI' AND gender = 'male' AND NOT is_super_over),
               (SELECT count(*) FROM analytics.deliveries_v1)
        """
    ).fetchone()
    if not raw_count or raw_count != odi_count:
        raise RuntimeError("The men's ODI tables do not preserve one row for each shared delivery.")


def run(conn: duckdb.DuckDBPyConnection, output: Path, sources: Path) -> None:
    staging = output.with_suffix(".staging.duckdb")
    for path in (staging, Path(str(staging) + ".wal")):
        if path.exists():
            path.unlink()
    # Row order of the published tables does not matter; keeping insertion order
    # forces the 12M-row delivery join to materialize and spill to disk.
    conn.execute("SET preserve_insertion_order = false")
    conn.execute("SET memory_limit = '8GB'")
    conn.execute(f"ATTACH '{staging}' AS out")
    conn.execute("CREATE SCHEMA IF NOT EXISTS out.analytics")
    conn.execute(f"ATTACH IF NOT EXISTS '{output.parent / 'odi_analytics.duckdb'}' AS espn_db (READ_ONLY)")
    try:
        conn.execute(PLAYERS_SQL.format(people=sources / "cricsheet" / "people.csv"))
        orphan_alignment.run(conn)
        conn.execute(BACKBONE_SQL.format(names=sources / "cricsheet" / "names.csv"))
        conn.execute(FINAL_SQL)
        conn.execute(COVERAGE_SQL.format(names=sources / "cricsheet" / "names.csv"))
        conn.execute(ODI_METADATA_SQL)
        conn.execute(PLAYER_COUNTS_SQL)
        conn.execute(
            "CREATE OR REPLACE TABLE out.analytics.source_fixture_map AS "
            "SELECT * FROM enrich.fixture_match"
        )
    finally:
        conn.execute("DETACH out")
    # Views are created on a direct connection so they reference the file's
    # own catalog rather than the build-time alias.
    published = duckdb.connect(str(staging))
    try:
        for name, where in VIEWS.items():
            published.execute(f"CREATE OR REPLACE VIEW analytics.{name} AS SELECT * FROM analytics.deliveries WHERE {where}")
        build_shared_odi_tables(published)
    finally:
        published.close()
    os.replace(staging, output)
