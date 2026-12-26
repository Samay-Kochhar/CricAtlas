"""Batting rankings from verified scorecards for a complete named edition."""

from backend.app.multiformat.execution import rank_rows
from backend.app.multiformat.service import _batting_rates, _rows

METRICS = {"runs", "balls", "average", "strike_rate", "fours", "sixes"}


def reviewed_edition(conn, plan, scope):
    if (
        plan.intent != "ranking" or plan.role != "batting" or plan.players
        or not scope.competition or scope.season_start is None
        or scope.gender not in (None, "male") or scope.format not in (None, "T20 domestic")
        or scope.formats or scope.competitions or scope.excluded_competitions
        or plan.dimensions or plan.phase or plan.over_from or plan.over_to
        or plan.years or plan.year_from or plan.year_to
        or plan.venue or plan.opponent or plan.lines or plan.lengths
        or plan.bowler_styles or plan.bowler_arm or plan.bowler_kind
        or not set(plan.metrics) <= METRICS
    ):
        return None
    if not conn.execute("""
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'analytics' AND table_name = 'reviewed_batting_scorecards'
          AND column_name = 'division'
    """).fetchone():
        return None
    return conn.execute("""
        SELECT season, count(DISTINCT match_id) AS matches
        FROM analytics.reviewed_batting_scorecards
        WHERE competition = ? AND starts_with(season, ?) AND division = ?
        GROUP BY season
    """, [scope.competition, str(scope.season_start), scope.division]).fetchone()


def ranking(service, scope, season, plan, minimum):
    with service._connect() as conn:
        rows = _rows(conn, """
            SELECT player_id, min(player_name) AS name, count(DISTINCT match_id) AS matches,
                sum(balls) AS balls, sum(runs) AS runs, sum(dismissals) AS dismissals,
                sum(fours) AS fours, sum(sixes) AS sixes
            FROM analytics.reviewed_batting_scorecards
            WHERE competition = ? AND season = ? AND division = ? GROUP BY player_id
        """, [scope.competition, season, scope.division])
    rows = [_batting_rates(row) for row in rows]
    for row in rows:
        row.pop("dot_ball_pct")
    return rank_rows(rows, "batting", minimum, plan.metrics[0],
                     None if plan.all_players else plan.limit, plan.descending, plan.thresholds)
