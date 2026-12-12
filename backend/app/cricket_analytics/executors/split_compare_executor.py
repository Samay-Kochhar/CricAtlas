from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.app.cricket_analytics.cricket_definitions import boundary_predicate
from backend.app.cricket_analytics.dismissal_sql import (
    OWN_DISMISSAL,
    batting_relation_sql,
    batting_query_scope,
)
from backend.app.cricket_analytics.ontology import METRICS
from backend.app.cricket_analytics.cricket_definitions import phase_case_expression
from backend.app.cricket_analytics.match_lighting import (
    is_lighting_value,
    split_case_expression as lighting_split_case_expression,
)
from backend.app.cricket_analytics.metric_registry import split_metric_expression
from backend.app.cricket_analytics.query_builders.aggregate_builder import (
    BOWLER_WICKET,
    LEGAL_BALL,
    _clean_sql,
    _filter_clauses,
)
from backend.app.cricket_analytics.schemas import CricketQueryPlan, QueryBuildResult


SUPPORTED_SPLITS = {
    "phase",
    "batter_hand",
    "bowling_style_group",
    "balls_faced_window",
    "over_range",
    "match_lighting",
}
SUPPORTED_METRICS = {
    "batting_strike_rate",
    "economy_rate",
    "runs_scored",
    "run_rate",
    "dot_ball_percentage",
    "batter_dot_ball_percentage",
    "bowler_dot_ball_percentage",
    "boundary_percentage",
    "wickets",
    "wickets_taken",
    "dismissal_rate",
}


@dataclass(frozen=True, slots=True)
class SplitCompareBuild:
    query: QueryBuildResult
    value_a_column: str
    value_b_column: str
    sample_a_column: str
    sample_b_column: str
    split_a_label: str
    split_b_label: str
    minimum_sample: int


def build_split_compare_query(plan: CricketQueryPlan) -> SplitCompareBuild:
    if plan.split_by not in SUPPORTED_SPLITS:
        raise ValueError(unsupported_reason(plan))
    if plan.metric not in SUPPORTED_METRICS:
        raise ValueError(unsupported_reason(plan))

    entity_expression, entity_alias = _entity_sql(plan.entity)
    split_case, split_a, split_b, split_a_label, split_b_label, split_params = (
        _split_sql(plan)
    )
    value_a_column = f"{_safe_identifier(split_a_label)}_value"
    value_b_column = f"{_safe_identifier(split_b_label)}_value"
    sample_a_column = f"{_safe_identifier(split_a_label)}_sample"
    sample_b_column = f"{_safe_identifier(split_b_label)}_sample"
    sample_expression = _sample_expression(plan)
    metric_expression = _metric_expression(plan)
    difference_expression = _difference_expression(plan, value_a_column, value_b_column)
    rank_expression = _rank_expression(plan, difference_expression)
    minimum_sample = _minimum_sample(plan)
    limit = plan.limit or 10
    is_named_comparison = plan.entity in plan.filters
    per_category = plan.question_subject == "split_leaders"
    if per_category and (plan.split_by, plan.entity, plan.metric) != ("match_lighting", "batter", "runs_scored"):
        raise ValueError(unsupported_reason(plan))

    where_clauses = ["1 = 1"]
    filter_params: list[Any] = []
    skip_filters = _split_filter_keys(plan)
    for clause, clause_params in _filter_clauses(
        {key: value for key, value in plan.filters.items() if key not in skip_filters},
        entity=plan.entity,
    ):
        where_clauses.append(clause)
        filter_params.extend(clause_params)

    eligibility_clause = (
        f"WHERE ({value_a_column} IS NOT NULL OR {value_b_column} IS NOT NULL)"
        if is_named_comparison
        else (
            f"WHERE {value_a_column} IS NOT NULL "
            f"AND {value_b_column} IS NOT NULL "
            f"AND {sample_a_column} >= ? "
            f"AND {sample_b_column} >= ?"
        )
    )
    params = [*split_params, *filter_params]
    if not is_named_comparison and not per_category:
        params.extend([minimum_sample, minimum_sample])
    minimum_sample = minimum_sample if not per_category or plan.minimum_sample_explicit else 0

    batting, ball_context = batting_query_scope(plan)
    relation = batting_relation_sql() if batting else "analytics.deliveries_v1"
    dismissal_sql = (
        "is_batter_dismissal"
        if batting
        else (
            BOWLER_WICKET
            if plan.entity == "bowler" and plan.question_subject == "matchup"
            else OWN_DISMISSAL
        )
    )
    if batting and ball_context:
        where_clauses.append("NOT synthetic_dismissal")
    sql = f"""
            WITH bucketed AS (
              SELECT
                {entity_expression} AS entity,
                {split_case} AS split_value,
                p_match,
                {"TRY_CAST(date AS DATE) AS match_date," if per_category else ""}
                inns,
                team_bat,
                CASE WHEN TRY_CAST(ballfaced AS INTEGER) = 1 THEN 1 ELSE 0 END AS balls_faced,
                CASE WHEN {"NOT synthetic_dismissal AND " if batting else ""}{LEGAL_BALL} THEN 1 ELSE 0 END AS legal_balls,
                CASE WHEN TRY_CAST(ballfaced AS INTEGER) = 1 THEN TRY_CAST(batruns AS INTEGER) ELSE 0 END AS runs_scored,
                CASE WHEN {"NOT synthetic_dismissal" if batting else "TRUE"} THEN TRY_CAST(bowlruns AS INTEGER) ELSE 0 END AS runs_conceded,
                CASE WHEN {"NOT synthetic_dismissal AND " if batting else ""}{BOWLER_WICKET} THEN 1 ELSE 0 END AS wickets,
                CASE WHEN {dismissal_sql} THEN 1 ELSE 0 END AS dismissals,
                CASE WHEN TRY_CAST(ballfaced AS INTEGER) = 1 AND COALESCE(TRY_CAST(batruns AS INTEGER), 0) = 0 THEN 1 ELSE 0 END AS dot_balls,
                CASE WHEN {"NOT synthetic_dismissal AND " if batting else ""}{LEGAL_BALL} AND COALESCE(TRY_CAST(bowlruns AS INTEGER), 0) = 0 THEN 1 ELSE 0 END AS bowler_dot_balls,
                CASE WHEN {_boundary_condition(plan)} THEN 1 ELSE 0 END AS boundary_balls
              FROM {relation}
              WHERE {' AND '.join(where_clauses)}
                AND NULLIF(TRIM(CAST({entity_expression} AS VARCHAR)), '') IS NOT NULL
            ),
            split_rows AS (
              SELECT
                entity,
                split_value,
                {"MIN(match_date) AS first_match, MAX(match_date) AS last_match," if per_category else ""}
                COUNT(DISTINCT p_match) AS matches,
                COUNT(DISTINCT CAST(p_match AS VARCHAR) || ':' || CAST(inns AS VARCHAR) || ':' || CAST(team_bat AS VARCHAR)) AS innings,
                SUM(balls_faced) AS balls_faced,
                SUM(legal_balls) AS legal_balls,
                SUM(runs_scored) AS runs_scored,
                SUM(runs_conceded) AS runs_conceded,
                SUM(wickets) AS wickets,
                SUM(dismissals) AS dismissals,
                SUM(dot_balls) AS dot_balls,
                SUM(bowler_dot_balls) AS bowler_dot_balls,
                SUM(boundary_balls) AS boundary_balls,
                {sample_expression} AS sample_size,
                {metric_expression} AS metric_value
              FROM bucketed
              WHERE split_value IN ('{split_a}', '{split_b}')
              GROUP BY entity, split_value
            )
            """
    if per_category:
        eligibility = []
        if plan.minimum_sample_explicit and plan.minimum_sample:
            for field, column in (
                ("balls", "balls_faced"), ("legal_balls", "legal_balls"),
                ("innings", "innings"), ("matches", "matches"),
            ):
                threshold = getattr(plan.minimum_sample, field)
                if threshold is not None:
                    eligibility.append(f"{column} >= ?")
                    params.append(threshold)
        eligible_sql = " AND ".join(["metric_value IS NOT NULL", *eligibility])
        sql += f"""
            SELECT split_value, entity AS {entity_alias}, metric_value, sample_size, matches,
                MIN(first_match) OVER () AS first_match, MAX(last_match) OVER () AS last_match
            FROM split_rows
            WHERE {eligible_sql}
            QUALIFY RANK() OVER (PARTITION BY split_value ORDER BY metric_value DESC) <= ?
            ORDER BY CASE WHEN split_value = '{split_a}' THEN 0 ELSE 1 END,
                     metric_value DESC, entity ASC
            """
        columns = ["split_value", entity_alias, "metric_value", "sample_size", "matches", "first_match", "last_match"]
        params.append(limit)
    else:
        params.append(limit)
        sql += f""",
            pivoted AS (
              SELECT
                entity AS {entity_alias},
                MAX(CASE WHEN split_value = '{split_a}' THEN metric_value END) AS {value_a_column},
                MAX(CASE WHEN split_value = '{split_b}' THEN metric_value END) AS {value_b_column},
                MAX(CASE WHEN split_value = '{split_a}' THEN sample_size END) AS {sample_a_column},
                MAX(CASE WHEN split_value = '{split_b}' THEN sample_size END) AS {sample_b_column}
              FROM split_rows
              GROUP BY entity
            )
            SELECT
              {entity_alias},
              {value_a_column},
              {value_b_column},
              {difference_expression} AS difference,
              {sample_a_column},
              {sample_b_column},
              {rank_expression} AS rank_value
            FROM pivoted
            {eligibility_clause}
            ORDER BY rank_value DESC, {sample_a_column} + {sample_b_column} DESC
            LIMIT ?
            """
        columns = [entity_alias, value_a_column, value_b_column, "difference",
                   sample_a_column, sample_b_column, "rank_value"]
    return SplitCompareBuild(
        query=QueryBuildResult(
            sql=_clean_sql(sql),
            params=params,
            columns=columns,
            metric_column="metric_value" if per_category else "difference",
            sample_columns=["sample_size"] if per_category else [sample_a_column, sample_b_column],
            description=f"Semantic V2 split comparison over {plan.split_by}: {split_a_label} versus {split_b_label}",
        ),
        value_a_column=value_a_column,
        value_b_column=value_b_column,
        sample_a_column=sample_a_column,
        sample_b_column=sample_b_column,
        split_a_label=split_a_label,
        split_b_label=split_b_label,
        minimum_sample=minimum_sample,
    )


def unsupported_reason(plan: CricketQueryPlan) -> str:
    if plan.split_by not in SUPPORTED_SPLITS:
        split = f" by {plan.split_by}" if plan.split_by else ""
        return f"Split comparison{split} is understood, but this split type is not implemented yet."
    if plan.metric not in SUPPORTED_METRICS:
        return f"Split comparison for metric {plan.metric} is understood, but that metric is not implemented yet."
    return "Split comparison was understood, but the V2 split_compare executor could not build a safe query."


def _entity_sql(entity: str) -> tuple[str, str]:
    if entity == "bowler":
        return "bowl", "bowler"
    if entity == "team":
        return "team_bat", "team"
    return "bat", "batter"


def _split_sql(plan: CricketQueryPlan) -> tuple[str, str, str, str, str, list[Any]]:
    compare_values = plan.compare_values or []
    if plan.split_by == "phase":
        split_a, split_b = _two_values(compare_values, "powerplay", "death")
        split_case = phase_case_expression()
        return split_case, split_a, split_b, split_a, split_b, []
    if plan.split_by == "batter_hand":
        split_a, split_b = _two_values(compare_values, "LHB", "RHB")
        return (
            "bat_hand",
            split_a,
            split_b,
            _hand_label(split_a),
            _hand_label(split_b),
            [],
        )
    if plan.split_by == "bowling_style_group":
        split_a, split_b = _two_values(compare_values, "wrist_spin", "finger_spin")
        split_case = (
            "CASE "
            "WHEN bowl_style IN ('LBG', 'LB', 'LWS') THEN 'wrist_spin' "
            "WHEN bowl_style IN ('OB', 'SLA', 'SLO') THEN 'finger_spin' "
            "WHEN bowl_kind = 'pace bowler' THEN 'pace' "
            "WHEN bowl_kind = 'spin bowler' THEN 'spin' "
            "ELSE NULL END"
        )
        return split_case, split_a, split_b, split_a, split_b, []
    if plan.split_by == "match_lighting":
        # Literal stored categories only; the values are validated against the
        # registry before they reach SQL.
        if len(compare_values) != 2 or not all(
            is_lighting_value(value) for value in compare_values
        ):
            raise ValueError(
                "Match-lighting splits require two recorded lighting categories."
            )
        split_a, split_b = compare_values[0], compare_values[1]
        return lighting_split_case_expression(), split_a, split_b, split_a, split_b, []
    if plan.split_by == "balls_faced_window":
        split_a, split_b = _two_values(
            compare_values, "after_20_balls", "first_20_balls"
        )
        split_case = (
            "CASE WHEN TRY_CAST(cur_bat_bf AS INTEGER) <= 20 THEN 'first_20_balls' "
            "WHEN TRY_CAST(cur_bat_bf AS INTEGER) > 20 THEN 'after_20_balls' ELSE NULL END"
        )
        return split_case, split_a, split_b, split_a, split_b, []
    if plan.split_by == "over_range":
        explicit_ranges = [_parse_over_range_label(value) for value in compare_values]
        if len(explicit_ranges) >= 2 and all(
            item is not None for item in explicit_ranges[:2]
        ):
            first = explicit_ranges[0]
            second = explicit_ranges[1]
            assert first is not None and second is not None
            split_a, split_b = compare_values[0], compare_values[1]
            split_case = (
                "CASE WHEN TRY_CAST(over AS DOUBLE) >= ? AND TRY_CAST(over AS DOUBLE) <= ? THEN "
                f"'{split_a}' WHEN TRY_CAST(over AS DOUBLE) >= ? AND TRY_CAST(over AS DOUBLE) <= ? THEN "
                f"'{split_b}' ELSE NULL END"
            )
            # Stored `over` is the 1-based over number, so human overs are inclusive.
            return (
                split_case,
                split_a,
                split_b,
                split_a,
                split_b,
                [
                    float(first[0]),
                    float(first[1]),
                    float(second[0]),
                    float(second[1]),
                ],
            )
        start, end = _over_range(plan)
        split_a = f"overs_{start}_to_{end}"
        split_b = f"before_over_{start}"
        split_case = (
            "CASE WHEN TRY_CAST(over AS DOUBLE) >= ? AND TRY_CAST(over AS DOUBLE) <= ? THEN "
            f"'{split_a}' WHEN TRY_CAST(over AS DOUBLE) < ? THEN '{split_b}' ELSE NULL END"
        )
        return (
            split_case,
            split_a,
            split_b,
            split_a,
            split_b,
            [float(start), float(end), float(start)],
        )
    raise ValueError(unsupported_reason(plan))


def _two_values(
    compare_values: list[str], default_a: str, default_b: str
) -> tuple[str, str]:
    if len(compare_values) >= 2:
        return compare_values[0], compare_values[1]
    return default_a, default_b


def _over_range(plan: CricketQueryPlan) -> tuple[int, int]:
    value = plan.filters.get("over_range")
    if isinstance(value, list) and value:
        start = int(value[0])
        end = int(value[-1])
        return start, end
    return 15, 20


def _parse_over_range_label(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"overs_(\d{1,2})_to_(\d{1,2})", value)
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    return (start, end) if 1 <= start <= end <= 50 else None


def _metric_expression(plan: CricketQueryPlan) -> str:
    try:
        return split_metric_expression(plan.metric, entity=plan.entity)
    except KeyError as exc:
        raise ValueError(unsupported_reason(plan)) from exc


def _sample_expression(plan: CricketQueryPlan) -> str:
    if METRICS[plan.metric].denominator == "legal_balls" or plan.metric in {
        "economy_rate",
        "run_rate",
        "wickets",
    }:
        return "SUM(legal_balls)"
    return "SUM(balls_faced)"


def _difference_expression(
    plan: CricketQueryPlan, value_a_column: str, value_b_column: str
) -> str:
    if plan.explanation_intent == "canonical cricket meaning":
        return f"{value_a_column} - {value_b_column}"
    if plan.split_by == "balls_faced_window":
        return f"{value_b_column} - {value_a_column}"
    if plan.split_by == "batter_hand" and METRICS[plan.metric].good_direction == "asc":
        return f"{value_b_column} - {value_a_column}"
    return f"{value_a_column} - {value_b_column}"


def _rank_expression(plan: CricketQueryPlan, difference_expression: str) -> str:
    if plan.question_subject == "split_ranking_absolute":
        return f"ABS({difference_expression})"
    if plan.question_subject == "split_ranking_decrease":
        return f"-({difference_expression})"
    if plan.question_subject == "split_ranking_increase":
        return difference_expression
    if plan.split_by == "phase":
        return f"ABS({difference_expression})"
    return difference_expression


def _minimum_sample(plan: CricketQueryPlan) -> int:
    sample = plan.minimum_sample
    if sample is not None:
        if METRICS[plan.metric].denominator == "legal_balls" or plan.metric in {
            "economy_rate",
            "run_rate",
            "wickets",
        }:
            return sample.legal_balls or sample.balls or 24
        return sample.balls or sample.legal_balls or 20
    defaults = METRICS[plan.metric].minimum_sample
    return defaults.legal_balls or defaults.balls or 20


def _dot_ball_condition(plan: CricketQueryPlan) -> str:
    if plan.entity == "bowler":
        return f"{LEGAL_BALL} AND COALESCE(TRY_CAST(bowlruns AS INTEGER), 0) = 0"
    return "TRY_CAST(ballfaced AS INTEGER) = 1 AND COALESCE(TRY_CAST(batruns AS INTEGER), 0) = 0"


def _boundary_condition(plan: CricketQueryPlan) -> str:
    if plan.entity == "bowler":
        return f"{LEGAL_BALL} AND {boundary_predicate()}"
    return (
        f"TRY_CAST(ballfaced AS INTEGER) = 1 AND {boundary_predicate()}"
    )


def _split_filter_keys(plan: CricketQueryPlan) -> set[str]:
    if plan.split_by == "phase":
        return {"phase"}
    if plan.split_by == "batter_hand":
        return {"batter_hand"}
    if plan.split_by == "bowling_style_group":
        return {"bowling_style"}
    if plan.split_by == "over_range":
        return {"over_range"}
    if plan.split_by == "match_lighting":
        return {"match_lighting"}
    return set()


def _hand_label(value: str) -> str:
    if value == "LHB":
        return "left_handers"
    if value == "RHB":
        return "right_handers"
    return value.lower()


def _safe_identifier(value: str) -> str:
    cleaned = "".join(
        character.lower() if character.isalnum() else "_" for character in value
    )
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    if not cleaned:
        return "split"
    if cleaned[0].isdigit():
        return f"split_{cleaned}"
    return cleaned
