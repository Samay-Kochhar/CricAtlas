"""Execute a validated reading. All result values are calculated by DuckDB."""

from dataclasses import replace
from fractions import Fraction
from operator import eq, ge, gt, le, lt

from backend.app.multiformat.categories import T20_COMPETITIONS_COLUMN, label_t20_formats
from backend.app.multiformat.service import (
    _rows,
    _role_parts,
    _BALL_BATTING_AGG,
    PHASE_SQL,
    PHASES,
)


class AnyOf:
    """Deliveries matching any of several filters, each delivery counted once.

    The filters differ only in scope (format/competition); every other field
    (years, phase, bowling type, ...) is shared, so it is read from the first.
    """

    def __init__(self, filters):
        self.filters = tuple(filters)

    def sql(self):
        parts, params = [], []
        for flt in self.filters:
            where, values = flt.sql()
            parts.append(f"({where})")
            params.extend(values)
        return "(" + " OR ".join(parts) + ")", params

    def __getattr__(self, name):
        return getattr(self.filters[0], name)


def coverage(service, flt, by_year=False):
    where, params = flt.sql()
    dims = "d.format,d.gender"
    if flt.competition or flt.competitions:
        dims += ",d.competition"
    if by_year or flt.competition or flt.competitions:
        dims += ",d.year"
    with service._connect() as c:
        rows = _rows(
            c,
            f"""SELECT {dims}, {T20_COMPETITIONS_COLUMN},
            count(DISTINCT match_id) AS matches, min(match_date) AS first_match, max(match_date) AS last_match,
            count(*) AS deliveries, count(d.line) AS with_line, count(d.length) AS with_length,
            min(d.match_date) FILTER (d.line IS NOT NULL) AS first_line,
            min(d.match_date) FILTER (d.length IS NOT NULL) AS first_length,
            round(100.0*count(d.line)/count(*),1) AS line_pct,
            round(100.0*count(d.length)/count(*),1) AS length_pct
            FROM analytics.deliveries d WHERE {where} GROUP BY ALL ORDER BY {dims}""",
            params,
        )

    return label_t20_formats(rows)



_OPERATORS = {">": gt, ">=": ge, "=": eq, "<": lt, "<=": le}


def matches_threshold(row, role, threshold):
    metric = threshold.metric
    if metric in {"strike_rate", "average", "economy"}:
        if role == "batting":
            numerator = row["runs"] * (100 if metric == "strike_rate" else 1)
            denominator = row["balls"] if metric == "strike_rate" else row["dismissals"]
        else:
            numerator, denominator = {
                "strike_rate": (row["balls"], row["wickets"]),
                "average": (row["runs_conceded"], row["wickets"]),
                "economy": (6 * row["runs_conceded"], row["balls"]),
            }[metric]
        if not denominator:
            return False
        value = Fraction(numerator, denominator)
    else:
        value = row[metric]
    return _OPERATORS[threshold.operator](value, Fraction(str(threshold.value)))

def rank_rows(rows, role, min_balls, metric, limit, descending, thresholds, periods=(), period_key=None):
    if period_key is None:
        period_key = lambda row: ()
    rows = [
        r for r in rows if r["balls"] >= min_balls and r.get(metric) is not None
        and all(matches_threshold(r, role, threshold) for threshold in thresholds)
    ]
    desc = (
        descending
        if descending is not None
        else not (
            metric in {"average", "strike_rate", "economy"} and role == "bowling"
        )
    )
    rows.sort(
        key=lambda r: (
            period_key(r), -r[metric] if desc else r[metric], r["name"], r["player_id"]
        )
    )
    if limit is None or not periods:
        return rows[:limit]
    counts = {}
    ranked = []
    for row in rows:
        key = period_key(row)
        if counts.get(key, 0) < limit:
            ranked.append(row)
            counts[key] = counts.get(key, 0) + 1
    return ranked


def aggregate(
    service,
    flt,
    role,
    player_id=None,
    dimension=None,
    ranking=False,
    min_balls=0,
    metric="runs",
    limit=10,
    descending=None,
    combine_formats=False,
    periods=(),
    thresholds=(),
):
    where, params = flt.sql()
    # Career and scope totals include own non-striker dismissals. Per-ball
    # line/length and opponent-bowler statistics concern balls actually faced.
    per_ball = bool(
        dimension in {"line", "length"}
        or flt.bowler_styles
        or flt.bowler_arm
        or flt.bowler_kind
        or flt.lengths
        or flt.lines
    )
    source, key, agg, rates = _role_parts(role)
    if role == "batting" and per_ball:
        source, key, agg = "analytics.deliveries d", "batter_id", _BALL_BATTING_AGG
    groups = []
    if ranking:
        groups = [f"d.{key} AS player_id", "p.name"]
    elif dimension:
        if dimension not in {"line", "length", "venue", "format"}:
            raise ValueError("Invalid dimension")
        groups = [f"d.{dimension}"]
    elif combine_formats:
        # One row across every format in the filter, e.g. "T20I + T20 domestic".
        groups = ["string_agg(DISTINCT d.format, ' + ' ORDER BY d.format) AS format", "d.gender"]
    elif not periods:
        groups = ["d.format", "d.gender"]
    if periods:
        if not set(periods) <= {"year", "phase"}:
            raise ValueError("Invalid period")
        for period in periods:
            expression = PHASE_SQL if period == "phase" else "d.year"
            groups.append(f"({expression}) AS {period}")
            where += f" AND ({expression}) IS NOT NULL"
    if player_id:
        where += f" AND d.{key} = ?"
        params.append(player_id)
    if dimension in {"line", "length"}:
        where += f" AND d.{dimension} IS NOT NULL"
    join = f" JOIN analytics.players p ON p.player_id=d.{key}" if ranking else ""
    delivery_count = (
        "count(*) FILTER (d.faced)"
        if role == "batting" and not per_ball
        else "count(*)"
    )
    with service._connect() as c:
        competitions = (
            f", {T20_COMPETITIONS_COLUMN}"
            if not ranking and not periods and dimension in {None, "format"}
            else ""
        )
        rows = _rows(
            c,
            f"SELECT {', '.join(groups)}, min(d.match_date) AS first_match,max(d.match_date) AS last_match, {delivery_count} AS delivery_rows, {agg}{competitions} FROM {source}{join} WHERE {where} GROUP BY ALL",
            params,
        )
    rows = [rates(r) for r in label_t20_formats(rows)]
    if dimension in {"line", "length"}:
        total = sum(r["delivery_rows"] for r in rows)
        for r in rows:
            r["delivery_pct"] = (
                round(100 * r["delivery_rows"] / total, 2) if total else None
            )
    def period_key(row):
        return tuple(
            PHASES.index(row[p]) if p == "phase" else row[p] for p in periods
        )

    if ranking:
        return rank_rows(rows, role, min_balls, metric, limit, descending, thresholds, periods, period_key)

    elif periods:
        rows.sort(key=period_key)
    else:
        rows.sort(key=lambda r: -r["balls"])
    return rows


def partnerships(service, flt, player_ids=(), min_runs=None, limit=10):
    where, params = flt.sql()
    filter_params = list(params)
    # Segment on a change in unordered batting pair before applying named-pair
    # filters. This preserves separate stands after retirement or replacement.
    pairfilter = "TRUE"
    if len(player_ids) == 2:
        pairfilter = "a=? AND b=?"
        params += sorted(player_ids)
    elif len(player_ids) == 1:
        pairfilter = "(a=? OR b=?)"
        params += [player_ids[0], player_ids[0]]
    with service._connect() as c:
        missing = _rows(
            c,
            f"SELECT count(*) FILTER (d.non_striker_id IS NULL) AS missing,count(*) AS total FROM analytics.deliveries d WHERE {where}",
            filter_params,
        )[0]
        rows = _rows(
            c,
            f"""WITH pairs AS (
          SELECT d.*,
            CASE WHEN non_striker_id IS NOT NULL THEN least(batter_id,non_striker_id) END AS a,
            CASE WHEN non_striker_id IS NOT NULL THEN greatest(batter_id,non_striker_id) END AS b
          FROM analytics.deliveries d WHERE {where}
        ), changes AS (
          SELECT *,CASE WHEN lag(a||':'||b) OVER w = a||':'||b THEN 0 ELSE 1 END AS changed
          FROM pairs WINDOW w AS (PARTITION BY match_id,innings_no ORDER BY innings_delivery_seq)
        ), numbered AS (
          SELECT *,sum(changed) OVER (PARTITION BY match_id,innings_no ORDER BY innings_delivery_seq) AS stand
          FROM changes
        ), stands AS (
          SELECT a,b,match_id,innings_no,stand,sum(runs_total) AS runs,count(*) FILTER (is_legal) AS balls
          FROM numbered WHERE a IS NOT NULL AND b IS NOT NULL AND {pairfilter} GROUP BY ALL
        ) SELECT pa.name AS batter_1,pb.name AS batter_2,count(*) AS stands,
          sum(runs) AS partnership_runs,max(runs) AS best_stand,
          count(*) FILTER (runs>=50) AS fifty_plus_stands,count(*) FILTER (runs>=100) AS hundred_plus_stands,
          count(*) FILTER (runs>=?) AS qualifying_stands
          FROM stands JOIN analytics.players pa ON pa.player_id=a JOIN analytics.players pb ON pb.player_id=b
          GROUP BY ALL ORDER BY partnership_runs DESC,batter_1,batter_2 LIMIT ?""",
            [*params, min_runs or 0, limit],
        )
    return rows, missing


def venue_summary(service, flt):
    from backend.app.domain.venues import venue_id_sql, venue_display_sql

    where, params = flt.sql()
    identity = venue_id_sql("d.venue")
    with service._connect() as c:
        return _rows(
            c,
            f"""WITH innings AS (
          SELECT {identity} AS venue_id,any_value(d.venue) AS venue,d.match_id,d.innings_no,sum(d.runs_total) AS runs,
            count(*) FILTER (d.is_legal) AS balls
          FROM analytics.deliveries d WHERE {where} AND NOT coalesce(d.is_super_over,FALSE) GROUP BY ALL
        ) SELECT {venue_display_sql('venue_id','venue')} AS venue,count(DISTINCT match_id) AS matches,
          round(avg(runs) FILTER (innings_no=1),2) AS avg_first_innings_runs,
          round(avg(runs) FILTER (innings_no=2),2) AS avg_second_innings_runs,
          round(6.0*sum(runs)/nullif(sum(balls),0),2) AS run_rate
          FROM innings GROUP BY venue_id ORDER BY avg_first_innings_runs DESC NULLS LAST,venue""",
            params,
        )
