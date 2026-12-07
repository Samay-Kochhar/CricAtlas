"""Read-only men's ODI comparison. Reports are written to an ignored local directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


DEFAULT_OUTPUT = Path('tests/evals/results/multiformat/odi-store-comparison')
METRICS = ('deliveries', 'batter_runs', 'extras', 'team_runs', 'legal_balls', 'dismissals')
NOT_OUT = "('retired hurt', 'retired not out', 'retired not out (hurt)', 'not out')"


def checked_output(path: Path) -> Path:
    path = path.absolute()
    for component in reversed((path, *path.parents)):
        if 'sciebo' in component.name.casefold() or component.is_symlink():
            raise ValueError(f'Unsupported path: {path}')
    return path


def checked_file(path: Path) -> Path:
    path = checked_output(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def literal(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def attach(db: duckdb.DuckDBPyConnection, old: Path, shared: Path) -> None:
    db.execute(f'ATTACH {literal(checked_file(old))} AS legacy (READ_ONLY)')
    db.execute(f'ATTACH {literal(checked_file(shared))} AS shared (READ_ONLY)')


def prepare(db: duckdb.DuckDBPyConnection) -> None:
    db.execute(f'''
        CREATE TEMP TABLE old_balls AS
        SELECT p_match AS match_id, CAST(date AS DATE) AS match_date,
               trim(team_bat) AS batting_team, trim(team_bowl) AS bowling_team,
               CAST(inns AS INTEGER) AS innings_no, CAST(over AS INTEGER) AS over_no,
               CAST(ball AS INTEGER) AS slot, ball_id AS recorded_ball,
               p_bat AS batter_id, bat AS batter, p_bowl AS bowler_id, bowl AS bowler,
               CAST(batruns AS INTEGER) AS batter_runs, CAST(score AS INTEGER) AS team_runs,
               team_runs - batter_runs AS extras, TRY_CAST(wide AS INTEGER) AS wides,
               TRY_CAST(noball AS INTEGER) AS noballs, TRY_CAST(byes AS INTEGER) AS byes,
               TRY_CAST(legbyes AS INTEGER) AS legbyes, wides = 0 AND noballs = 0 AS legal,
               CASE WHEN TRY_CAST(out AS BOOLEAN) AND lower(trim(dismissal)) NOT IN {NOT_OUT}
                    THEN 1 ELSE 0 END AS dismissals,
               p_out AS out_id, dismissal AS wicket_kind, outcome,
               daynight, CASE WHEN TRY_CAST(control AS INTEGER) IN (0, 1)
                    THEN TRY_CAST(control AS INTEGER) = 1 END AS in_control,
               NULLIF(trim(line), '') AS line, NULLIF(trim(length), '') AS length,
               NULLIF(trim(shot), '') AS shot, TRY_CAST(wagonX AS INTEGER) AS wagon_x,
               TRY_CAST(wagonY AS INTEGER) AS wagon_y, TRY_CAST(wagonZone AS INTEGER) AS wagon_zone,
               TRY_CAST(target AS INTEGER) AS target_runs,
               TRY_CAST(max_balls AS INTEGER) AS target_balls,
               TRY_CAST(inns_runs_rem AS INTEGER) AS runs_remaining,
               TRY_CAST(inns_balls_rem AS INTEGER) AS balls_remaining
        FROM legacy.analytics.deliveries_v1;

        CREATE TEMP TABLE new_balls AS
        SELECT match_id, match_date, trim(batting_team) batting_team, trim(bowling_team) bowling_team,
               innings_no, over_no + 1 AS over_no, delivery_in_over AS slot,
               CAST(innings_delivery_seq AS VARCHAR) AS recorded_ball,
               batter_id, batter, bowler_id, bowler, runs_batter AS batter_runs, runs_total AS team_runs,
               runs_extras AS extras, wides, noballs, byes, legbyes, is_legal AS legal,
               CASE WHEN is_wicket AND lower(trim(wicket_kind)) NOT IN {NOT_OUT}
                    THEN 1 ELSE 0 END
               + CASE WHEN lower(trim(wicket2_kind)) NOT IN {NOT_OUT} AND player_out2 IS NOT NULL
                    THEN 1 ELSE 0 END AS dismissals,
               player_out_id AS out_id, wicket_kind, wicket2_kind, player_out2, non_boundary,
               in_control, line, length, shot, wagon_x, wagon_y, wagon_zone,
               target_runs, target_overs, score_source, is_super_over
        FROM shared.analytics.deliveries WHERE format = 'ODI' AND gender = 'male';
    ''')
    for side in ('old', 'new'):
        db.execute(f'''
            CREATE TEMP TABLE {side}_matches AS
            SELECT DISTINCT match_id, match_date, least(batting_team, bowling_team) AS team_a,
                   greatest(batting_team, bowling_team) AS team_b
            FROM {side}_balls;
        ''')
    db.execute('''
        CREATE TEMP TABLE common AS
        WITH old_unique AS (
            SELECT * FROM old_matches
            QUALIFY count(*) OVER (PARTITION BY match_date, team_a, team_b) = 1
                AND count(*) OVER (PARTITION BY match_id) = 1
        ), new_unique AS (
            SELECT * FROM new_matches
            QUALIFY count(*) OVER (PARTITION BY match_date, team_a, team_b) = 1
                AND count(*) OVER (PARTITION BY match_id) = 1
        )
        SELECT o.match_id AS old_id, n.match_id AS new_id, match_date, team_a, team_b
        FROM old_unique o JOIN new_unique n USING (match_date, team_a, team_b);

        CREATE TEMP TABLE fixture_links AS
        SELECT *, 'exact date and teams' AS basis FROM common
        UNION ALL
        SELECT o.match_id, n.match_id, o.match_date, n.team_a, n.team_b, 'reviewed World XI alias'
        FROM old_matches o JOIN new_matches n USING (match_id, match_date)
        WHERE (o.match_id, o.team_a, o.team_b, n.team_a, n.team_b) IN (
            ('221083', 'Australia', 'World-XI', 'Australia', 'ICC World XI'),
            ('221337', 'Australia', 'World-XI', 'Australia', 'ICC World XI')
        );
    ''')


def totals(db: duckdb.DuckDBPyConnection, by_innings: bool) -> str:
    label = 'innings' if by_innings else 'match'
    dimensions = ', innings_no, batting_team' if by_innings else ''
    for side in ('old', 'new'):
        db.execute(f'''
            CREATE TEMP TABLE {side}_{label}_totals AS
            SELECT old_id {dimensions}, count(*) AS deliveries,
                   sum(batter_runs) AS batter_runs, sum(extras) AS extras, sum(team_runs) AS team_runs,
                   count(*) FILTER (WHERE legal) AS legal_balls, sum(dismissals) AS dismissals
            FROM {side}_balls b JOIN common c ON b.match_id = c.{side}_id
            GROUP BY old_id {dimensions};
        ''')
    compared = ', '.join(f'o.{m} AS old_{m}, n.{m} AS new_{m}' for m in METRICS)
    db.execute(f'''
        CREATE TEMP TABLE {label}_comparison AS
        SELECT old_id, new_id, match_date, team_a, team_b {dimensions}, {compared}
        FROM old_{label}_totals o FULL JOIN new_{label}_totals n USING (old_id {dimensions})
        JOIN common USING (old_id);
    ''')
    return f'{label}_comparison'


def rows(db: duckdb.DuckDBPyConnection, query: str) -> list[dict]:
    result = db.execute(query)
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def coverage(db: duckdb.DuckDBPyConnection, side: str) -> dict:
    extra = ('count(daynight) AS lighting, count(runs_remaining) AS chase_runs_remaining,'
             'count(*) FILTER (WHERE innings_no = 2 AND target_balls > 0) AS target_balls'
             if side == 'old' else 'NULL::BIGINT AS lighting, NULL::BIGINT AS chase_runs_remaining, count(target_overs) AS target_overs')
    return rows(db, f'''
        SELECT count(*) AS deliveries, count(in_control) AS control_observations,
               count(line) AS line, count(length) AS length, count(shot) AS shot,
               count(*) FILTER (WHERE wagon_zone BETWEEN 1 AND 8) AS valid_wagon_zone,
               count(*) FILTER (WHERE wagon_x IS NOT NULL AND wagon_y IS NOT NULL
                                 AND (wagon_x <> 0 OR wagon_y <> 0)) AS valid_wagon_coordinates,
               count(target_runs) AS target_runs, {extra}
        FROM {side}_balls b JOIN common ON b.match_id = {side}_id
    ''')[0]


def reference_checks(db: duckdb.DuckDBPyConnection) -> dict:
    """Independent calculations for the two saved questions called out in issue 63."""
    old_rate = rows(db, '''
        WITH conditions AS (
            SELECT match_id, legal, batter_runs + wides + noballs AS conceded,
                   6.0 * (runs_remaining + team_runs) / NULLIF(balls_remaining + legal::INTEGER, 0) AS pre_rate
            FROM old_balls WHERE innings_no = 2 AND over_no BETWEEN 41 AND 50 AND bowler_id = '625383'
        )
        SELECT count(DISTINCT match_id) AS matches, count(*) FILTER (WHERE legal) AS balls,
               sum(conceded) AS runs, round(6.0 * runs / NULLIF(balls, 0), 2) AS economy
        FROM conditions WHERE pre_rate > 8
    ''')[0]
    shared_rates = rows(db, '''
        WITH pre_state AS (
            SELECT d.match_id, d.over_no, d.bowler_id, d.is_legal, d.target_runs, d.target_overs,
                   d.runs_batter + coalesce(d.wides, 0) + coalesce(d.noballs, 0) AS conceded,
                   coalesce(sum(d.runs_total) OVER previous, 0) AS runs_already_scored,
                   count(*) FILTER (d.is_legal) OVER previous AS legal_balls_used
            FROM shared.analytics.deliveries d JOIN common c ON d.match_id = c.new_id
            WHERE d.format = 'ODI' AND d.gender = 'male' AND d.innings_no = 2 AND NOT d.is_super_over
            WINDOW previous AS (PARTITION BY d.match_id ORDER BY d.innings_delivery_seq
                                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ), conditions AS (
            SELECT s.*, test, coalesce(s.target_runs, t.target_runs) AS known_target,
                   coalesce(s.target_overs, t.target_overs) AS known_overs,
                   floor(known_overs) * 6 + round((known_overs - floor(known_overs)) * 10) AS max_balls,
                   max_balls - legal_balls_used AS balls_remaining,
                   6.0 * (known_target - runs_already_scored) / NULLIF(balls_remaining, 0) AS pre_rate
            FROM pre_state s CROSS JOIN (VALUES ('recorded'), ('with_reviewed_target')) AS tests(test)
            LEFT JOIN reviewed_chase_targets t ON s.match_id = t.new_id AND test = 'with_reviewed_target'
            WHERE over_no BETWEEN 40 AND 49 AND bowler_id IN (
                SELECT player_id FROM shared.analytics.players WHERE cricinfo_id = '625383'
            )
        )
        SELECT test, count(DISTINCT match_id) FILTER (WHERE balls_remaining > 0 AND pre_rate > 8) AS matches,
               count(*) FILTER (WHERE balls_remaining > 0 AND pre_rate > 8 AND is_legal) AS balls,
               sum(conceded) FILTER (WHERE balls_remaining > 0 AND pre_rate > 8) AS runs,
               round(6.0 * runs / NULLIF(balls, 0), 2) AS economy,
               count(*) FILTER (WHERE known_target IS NULL OR known_overs IS NULL) AS missing_target_rows
        FROM conditions GROUP BY test
    ''')
    leaders = rows(db, '''
        WITH scored AS (
            SELECT daynight, batter, sum(batter_runs) AS runs
            FROM old_balls WHERE daynight IN ('day match', 'day/night match') GROUP BY ALL
        )
        SELECT * FROM scored QUALIFY rank() OVER (PARTITION BY daynight ORDER BY runs DESC) = 1
        ORDER BY daynight, batter
    ''')
    return {
        'bumrah_old_before_delivery': old_rate,
        'bumrah_shared_on_exact_common_matches': {rate.pop('test'): rate for rate in shared_rates},
        'old_lighting_leaders_pure_night_separate': leaders,
    }


def stage_delivery_fields(db: duckdb.DuckDBPyConnection, output: Path) -> dict:
    """List missing fields proposed for review only on fully matching overs."""
    db.execute('''
        CREATE TEMP TABLE old_events_for_fields AS
        SELECT f.new_id, b.*,
               CASE WHEN b.batting_team = 'World-XI' THEN 'ICC World XI' ELSE b.batting_team END AS team,
               to_json((slot, batter_id, bowler_id, batter_runs, team_runs, legal, wides, noballs,
                        byes, legbyes, dismissals, CASE WHEN dismissals > 0 THEN out_id END)) AS signature
        FROM old_balls b JOIN fixture_links f ON b.match_id = f.old_id
        WHERE innings_no IN (1, 2);

        CREATE TEMP TABLE new_events_for_fields AS
        SELECT n.*, n.match_id AS new_id, n.batting_team AS team,
               to_json((slot, bat.cricinfo_id, bowl.cricinfo_id, batter_runs, team_runs, legal,
                        coalesce(wides, 0), coalesce(noballs, 0), coalesce(byes, 0), coalesce(legbyes, 0),
                        dismissals, CASE WHEN dismissals > 0 THEN dismissed.cricinfo_id END)) AS signature,
               bat.cricinfo_id IS NOT NULL AND bowl.cricinfo_id IS NOT NULL AND n.wicket2_kind IS NULL
                   AND (n.dismissals = 0 OR dismissed.cricinfo_id IS NOT NULL) AS identities_known
        FROM new_balls n JOIN fixture_links f ON n.match_id = f.new_id
        LEFT JOIN shared.analytics.players bat ON n.batter_id = bat.player_id
        LEFT JOIN shared.analytics.players bowl ON n.bowler_id = bowl.player_id
        LEFT JOIN shared.analytics.players dismissed ON n.out_id = dismissed.player_id
        WHERE NOT n.is_super_over AND innings_no IN (1, 2);

        CREATE TEMP TABLE delivery_field_candidates AS
        WITH old_overs AS (
            SELECT new_id, innings_no, team, over_no, list(signature ORDER BY slot) AS content
            FROM old_events_for_fields GROUP BY ALL
            HAVING count(*) = count(DISTINCT slot) AND bool_and(batter_id IS NOT NULL AND bowler_id IS NOT NULL)
        ), new_overs AS (
            SELECT new_id, innings_no, team, over_no, list(signature ORDER BY slot) AS content
            FROM new_events_for_fields GROUP BY ALL
            HAVING count(*) = count(DISTINCT slot) AND bool_and(identities_known)
        ), agreeing_overs AS (
            SELECT new_id, innings_no, team, over_no
            FROM old_overs JOIN new_overs USING (new_id, innings_no, team, over_no, content)
        ), proposed AS (
            SELECT o.match_id AS old_id, o.recorded_ball AS old_ball_id, n.new_id,
                   CAST(n.recorded_ball AS BIGINT) AS innings_delivery_seq,
                   n.innings_no, n.team AS batting_team, n.over_no, n.slot,
                   CASE WHEN n.line IS NULL THEN o.line END AS line,
                   CASE WHEN n.length IS NULL THEN o.length END AS length,
                   CASE WHEN n.shot IS NULL THEN o.shot END AS shot,
                   CASE WHEN n.in_control IS NULL THEN o.in_control END AS in_control,
                   CASE WHEN o.wagon_zone BETWEEN 1 AND 8 AND o.wagon_x IS NOT NULL AND o.wagon_y IS NOT NULL
                          AND (o.wagon_x <> 0 OR o.wagon_y <> 0) AND (n.wagon_zone IS NULL OR n.wagon_zone = 0)
                          AND coalesce(n.wagon_x, 0) = 0 AND coalesce(n.wagon_y, 0) = 0
                        THEN struct_pack(x := o.wagon_x, y := o.wagon_y, zone := o.wagon_zone)
                   END AS wagon
            FROM agreeing_overs
            JOIN old_events_for_fields o USING (new_id, innings_no, team, over_no)
            JOIN new_events_for_fields n USING (new_id, innings_no, team, over_no, slot)
        )
        SELECT *, 'matching over positions, player IDs and scoring events' AS basis
        FROM proposed WHERE coalesce(line, length, shot) IS NOT NULL OR in_control IS NOT NULL OR wagon IS NOT NULL
    ''')
    export(db, output / 'delivery_fields_for_review_v1.csv',
           'SELECT * FROM delivery_field_candidates ORDER BY new_id, innings_no, innings_delivery_seq')
    return rows(db, '''
        SELECT count(*) AS deliveries, count(line) AS line, count(length) AS length,
               count(shot) AS shot, count(in_control) AS control_observations, count(wagon) AS wagon
        FROM delivery_field_candidates
    ''')[0]


def audit(db: duckdb.DuckDBPyConnection, output: Path) -> dict:
    prepare(db)
    output.mkdir(parents=True, exist_ok=True)
    db.execute('''
        CREATE TEMP TABLE reviewed_chase_targets AS
        SELECT new_id, match_date, team_a AS batting_team, team_b AS bowling_team, 2 AS innings_no,
               225 AS target_runs, 50 AS target_overs,
               'https://www.bcci.tv/matches/1d6ba63d-57e9-4e6e-be3c-f04f056c3543/afghanistan-vs-india' AS evidence_url
        FROM common WHERE new_id = '1144510' AND match_date = DATE '2019-06-22'
            AND team_a = 'Afghanistan' AND team_b = 'India'
    ''')
    export(db, output / 'reviewed_chase_targets_v1.csv', 'SELECT * FROM reviewed_chase_targets')
    export(db, output / 'fixture_links.csv', 'SELECT * FROM fixture_links ORDER BY match_date, old_id')
    export(db, output / 'ambiguous_match_keys.csv', '''
        WITH entries AS (
            SELECT 'old' AS side, * FROM old_matches UNION ALL SELECT 'shared', * FROM new_matches
        )
        SELECT side, match_date, team_a, team_b, list(match_id ORDER BY match_id) AS match_ids
        FROM entries GROUP BY side, match_date, team_a, team_b HAVING count(*) > 1
        ORDER BY side, match_date, team_a, team_b
    ''')
    export(db, output / 'fixture_lighting_v1.csv', '''
        SELECT old_id, new_id, f.match_date, f.team_a, f.team_b, basis,
               min(b.daynight) AS daynight, 'legacy.analytics.deliveries_v1.daynight' AS source_field
        FROM fixture_links f JOIN old_balls b ON f.old_id = b.match_id
        GROUP BY old_id, new_id, f.match_date, f.team_a, f.team_b, basis
        HAVING count(DISTINCT b.daynight) = 1 AND count(b.daynight) = count(*)
            AND min(b.daynight) IN ('day match', 'day/night match', 'night match')
        ORDER BY f.match_date, old_id
    ''')
    for by_innings in (False, True):
        comparison = totals(db, by_innings)
        order = 'old_id, innings_no, batting_team' if by_innings else 'old_id'
        export(db, output / f'{comparison}.csv', f'SELECT * FROM {comparison} ORDER BY {order}')
    differing = ' OR '.join(f'old_{metric} IS DISTINCT FROM new_{metric}' for metric in METRICS)
    export(db, output / 'delivery_candidates.csv', f'''
        WITH mismatched AS (SELECT * FROM innings_comparison WHERE {differing}),
        old_events AS (
            SELECT i.old_id, b.innings_no, b.batting_team, b.over_no, b.slot,
                   list(b ORDER BY b.recorded_ball, b.batter_id, b.bowler_id) AS events,
                   list((b.batter_runs,b.team_runs,b.legal,b.dismissals,b.wides,b.noballs,b.byes,b.legbyes)
                        ORDER BY (b.batter_runs,b.team_runs,b.legal,b.dismissals,b.wides,b.noballs,b.byes,b.legbyes)) AS scores
            FROM old_balls b JOIN mismatched i USING (innings_no, batting_team)
            WHERE b.match_id = i.old_id GROUP BY ALL
        ), new_events AS (
            SELECT i.old_id, b.innings_no, b.batting_team, b.over_no, b.slot,
                   list(b ORDER BY b.recorded_ball, b.batter_id, b.bowler_id) AS events,
                   list(b.scoring ORDER BY b.scoring) AS scores
            FROM (
                SELECT *, (batter_runs, team_runs, legal, dismissals, coalesce(wides, 0),
                    coalesce(noballs, 0), coalesce(byes, 0), coalesce(legbyes, 0)) AS scoring
                FROM new_balls
            ) b JOIN mismatched i USING (innings_no, batting_team)
            WHERE b.match_id = i.new_id GROUP BY ALL
        )
        SELECT old_id, new_id, innings_no, batting_team, over_no, slot, o.events AS old_events, n.events AS new_events
        FROM old_events o FULL JOIN new_events n USING (old_id, innings_no, batting_team, over_no, slot)
        JOIN common USING (old_id)
        WHERE o.scores IS DISTINCT FROM n.scores
        ORDER BY old_id, innings_no, batting_team, over_no, slot
    ''')
    participants = '''
        WITH old_players AS (
            SELECT DISTINCT batter_id AS id, batter AS name FROM old_balls
            UNION SELECT DISTINCT bowler_id, bowler FROM old_balls
            UNION SELECT DISTINCT out_id, NULL FROM old_balls WHERE out_id IS NOT NULL
        ), new_participants AS (
            SELECT DISTINCT batter_id AS id FROM new_balls UNION SELECT DISTINCT bowler_id FROM new_balls
            UNION SELECT DISTINCT out_id FROM new_balls WHERE out_id IS NOT NULL
        ), links AS (
            SELECT cricinfo_id, list(DISTINCT player_id ORDER BY player_id) AS catalog_ids,
                   list(DISTINCT player_id ORDER BY player_id) FILTER (WHERE n.id IS NOT NULL) AS odi_ids
            FROM shared.analytics.players p LEFT JOIN new_participants n ON p.player_id = n.id
            WHERE cricinfo_id IS NOT NULL GROUP BY cricinfo_id
        )
        SELECT id, list(DISTINCT name ORDER BY name) FILTER (WHERE name IS NOT NULL) AS names,
               catalog_ids, odi_ids
        FROM old_players LEFT JOIN links ON id = cricinfo_id GROUP BY ALL
    '''
    export(db, output / 'player_ids.csv', participants + ' ORDER BY id')
    for side in ('old', 'new'):
        export(db, output / f'{side}_unmatched.csv', f'''
            SELECT a.*, same_id.match_date AS other_date, same_id.team_a AS other_team_a,
                   same_id.team_b AS other_team_b, catalog.format AS shared_catalog_format,
                   catalog.start_date AS shared_catalog_date
            FROM {side}_matches a LEFT JOIN {'new' if side == 'old' else 'old'}_matches same_id USING (match_id)
            LEFT JOIN shared.analytics.matches catalog USING (match_id)
            WHERE NOT EXISTS (SELECT 1 FROM common WHERE {side}_id = a.match_id)
            ORDER BY a.match_date, a.match_id
        ''')
    summary = {
        side: rows(db, f'''SELECT count(*) AS deliveries, count(DISTINCT match_id) AS matches,
                          min(match_date) AS first_match, max(match_date) AS last_match FROM {side}_balls''')[0]
        for side in ('old', 'new')
    }
    summary['shared_odis_by_gender'] = rows(db, '''
        SELECT gender, count(*) AS deliveries, count(DISTINCT match_id) AS matches
        FROM shared.analytics.deliveries WHERE format = 'ODI' GROUP BY gender ORDER BY gender
    ''')
    summary['common'] = rows(db, 'SELECT count(*) AS matches FROM common')[0]['matches']
    summary['links_by_basis'] = rows(db, 'SELECT basis, count(*) AS matches FROM fixture_links GROUP BY basis ORDER BY basis')
    summary['differences'] = {
        table: rows(db, 'SELECT ' + ', '.join(
            f'count(*) FILTER (WHERE old_{m} IS DISTINCT FROM new_{m}) AS {m}' for m in METRICS
        ) + f' FROM {table}_comparison')[0]
        for table in ('match', 'innings')
    }
    summary['old_player_id_links'] = rows(db, f'''
        SELECT count(*) AS ids, count(*) FILTER (WHERE len(odi_ids) = 1) AS one_odi_id,
               count(*) FILTER (WHERE len(odi_ids) > 1) AS ambiguous,
               count(*) FILTER (WHERE odi_ids IS NULL) AS unresolved FROM ({participants})
    ''')[0]
    summary['common_field_coverage'] = {side: coverage(db, side) for side in ('old', 'new')}
    summary['reference_checks'] = reference_checks(db)
    summary['missing_field_candidates_for_review'] = stage_delivery_fields(db, output)
    summary['edge_case_counts'] = {
        'old': rows(db, '''
            SELECT count(*) FILTER (WHERE wides > 0) AS wides, count(*) FILTER (WHERE noballs > 0) AS no_balls,
                   count(*) FILTER (WHERE dismissals > 0 AND out_id <> batter_id) AS non_striker_outs,
                   count(*) FILTER (WHERE lower(trim(wicket_kind)) IN ('retired hurt','retired not out','retired not out (hurt)')) AS retirements,
                   count(*) FILTER (WHERE batter_runs = 6 AND outcome = 'six') AS boundary_sixes,
                   count(*) FILTER (WHERE batter_runs = 6 AND outcome = 'run') AS sixes_recorded_as_runs
            FROM old_balls
        ''')[0],
        'new': rows(db, '''
            SELECT count(*) FILTER (WHERE wides > 0) AS wides, count(*) FILTER (WHERE noballs > 0) AS no_balls,
                   count(*) FILTER (WHERE dismissals > 0 AND out_id <> batter_id) AS non_striker_outs,
                   count(*) FILTER (WHERE wicket2_kind IS NOT NULL) AS second_dismissal_records,
                   count(*) FILTER (WHERE batter_runs = 6 AND non_boundary IS FALSE) AS boundary_sixes,
                   count(*) FILTER (WHERE batter_runs = 6 AND non_boundary IS TRUE) AS sixes_recorded_as_runs
            FROM new_balls
        ''')[0],
    }
    summary['delivery_candidates_scope'] = (
        'Shows scoring-position differences in innings whose totals or event counts differ. '
        'A missing or extra event can shift later positions. No verified delivery links are implied.'
    )
    return summary


def export(db: duckdb.DuckDBPyConnection, path: Path, query: str) -> None:
    db.execute(f'COPY ({query}) TO {literal(checked_output(path))} (FORMAT CSV, HEADER)')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-db', type=Path, default=Path('data/odi_analytics.duckdb'))
    parser.add_argument('--shared-db', type=Path, default=Path('data/cricket_all.duckdb'))
    parser.add_argument('--reference-db', type=Path, help='Optional Tigzig copy for a source coverage check.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = checked_output(args.output)
    with duckdb.connect() as db:
        attach(db, args.old_db, args.shared_db)
        if args.reference_db:
            db.execute(f'ATTACH {literal(checked_file(args.reference_db))} AS tigzig (READ_ONLY)')
        summary = audit(db, output)
        if args.reference_db:
            summary['tigzig_odis_by_gender'] = rows(db, '''
                SELECT gender, count(*) AS deliveries, count(DISTINCT match_id) AS matches,
                       min(start_date) AS first_match, max(start_date) AS last_match
                FROM tigzig.main.ball_by_ball WHERE match_type = 'ODI' GROUP BY gender ORDER BY gender
            ''')
        report = json.dumps(summary, default=str, indent=2)
        checked_output(output / 'summary.json').write_text(report + '\n')
        print(report)


if __name__ == '__main__':
    main()
