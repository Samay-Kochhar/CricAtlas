-- Recover missing ball details only when an entire over agrees on player IDs,
-- slot order, runs, extras and dismissals. A shifted or ambiguous over cannot
-- supply enrichment. Never change runs, deliveries or any recorded detail.
CREATE OR REPLACE TABLE out.analytics.odi_historical_delivery_links AS
WITH fixtures AS (
    SELECT match_id, start_date,
           CASE WHEN match_id = 'aucb-21294' THEN '1445820' ELSE match_id END AS source_match_id
    FROM out.analytics.matches
    WHERE format = 'ODI' AND gender = 'male'
      AND match_id IN ('aucb-21294', '1445820', '1457469', '1468881', '1468880',
                       '1457464', '1457466', '1457467')
), historical AS (
    SELECT f.match_id, f.source_match_id, b.innings AS innings_no, b.over_1b - 1 AS over_no,
           b.batting_team, b.bowling_team, b.ball_no AS slot,
           to_json((slot, b.batter_src_id, b.bowler_src_id, b.runs_bat, b.runs_bat + b.extras,
                    coalesce(b.wide_runs, 0), coalesce(b.noball_runs, 0),
                    coalesce(b.bye_runs, 0), coalesce(b.legbye_runs, 0),
                    b.is_wicket AND lower(coalesce(b.dismissal_type, '')) NOT IN
                    ('retired hurt', 'retired not out', 'retired not out (hurt)', 'not out'),
                    CASE WHEN b.is_wicket AND lower(coalesce(b.dismissal_type, '')) NOT IN
                    ('retired hurt', 'retired not out', 'retired not out (hurt)', 'not out')
                    THEN b.player_out_src_id END)) AS signature,
           nullif(trim(b.line), '') AS line, nullif(trim(b.length), '') AS length,
           nullif(trim(b.shot), '') AS shot,
           CASE WHEN b.control_raw IN (0, 1) THEN b.control_raw = 1 END AS in_control,
           b.wagon_x, b.wagon_y, b.wagon_zone
    FROM fixtures f JOIN enrich.balls b ON b.fixture_id = f.source_match_id AND b.match_date = f.start_date
    WHERE b.src = 'espn' AND b.innings IN (1, 2)
      AND b.batter_src_id IS NOT NULL AND b.bowler_src_id IS NOT NULL
), shared AS (
    SELECT d.*,
           d.delivery_in_over AS slot,
           to_json((slot, bat.cricinfo_id, bowl.cricinfo_id, d.runs_batter, d.runs_total,
                    coalesce(d.wides, 0), coalesce(d.noballs, 0),
                    coalesce(d.byes, 0), coalesce(d.legbyes, 0),
                    d.is_wicket, CASE WHEN d.is_wicket THEN dismissed.cricinfo_id END)) AS signature,
           bat.cricinfo_id IS NOT NULL AND bowl.cricinfo_id IS NOT NULL AND d.wicket2_kind IS NULL
               AND (NOT d.is_wicket OR dismissed.cricinfo_id IS NOT NULL) AS identities_known
    FROM out.analytics.deliveries d JOIN fixtures f USING (match_id)
    LEFT JOIN out.analytics.players bat ON bat.player_id = d.batter_id
    LEFT JOIN out.analytics.players bowl ON bowl.player_id = d.bowler_id
    LEFT JOIN out.analytics.players dismissed ON dismissed.player_id = d.player_out_id
    WHERE NOT d.is_super_over AND d.innings_no IN (1, 2)
), historical_overs AS (
    SELECT match_id, innings_no, over_no, batting_team, bowling_team,
           list(signature ORDER BY slot) AS content
    FROM historical GROUP BY ALL HAVING count(*) = count(DISTINCT slot)
), shared_overs AS (
    SELECT match_id, innings_no, over_no, batting_team, bowling_team,
           list(signature ORDER BY slot) AS content
    FROM shared GROUP BY ALL HAVING count(*) = count(DISTINCT slot) AND bool_and(identities_known)
), verified AS (
    SELECT match_id, innings_no, over_no, batting_team, bowling_team
    FROM historical_overs JOIN shared_overs
        USING (match_id, innings_no, over_no, batting_team, bowling_team, content)
), missing AS (
    SELECT match_id, innings_no, n.innings_delivery_seq, h.source_match_id, n.over_no, n.slot,
           CASE WHEN n.line IS NULL THEN h.line END AS line,
           CASE WHEN n.length IS NULL THEN h.length END AS length,
           CASE WHEN n.shot IS NULL THEN h.shot END AS shot,
           CASE WHEN n.in_control IS NULL THEN h.in_control END AS in_control,
           CASE WHEN h.wagon_zone BETWEEN 1 AND 8
                 AND h.wagon_x IS NOT NULL AND h.wagon_y IS NOT NULL AND (h.wagon_x <> 0 OR h.wagon_y <> 0)
                 AND coalesce(n.wagon_zone, 0) = 0 AND coalesce(n.wagon_x, 0) = 0 AND coalesce(n.wagon_y, 0) = 0
                THEN struct_pack(x := h.wagon_x, y := h.wagon_y, zone := h.wagon_zone) END AS wagon
    FROM verified JOIN historical h USING (match_id, innings_no, over_no, batting_team, bowling_team)
    JOIN shared n USING (match_id, innings_no, over_no, batting_team, bowling_team, slot)
)
SELECT * FROM missing
WHERE coalesce(line, length, shot) IS NOT NULL OR in_control IS NOT NULL OR wagon IS NOT NULL;

UPDATE out.analytics.deliveries d
SET line = coalesce(d.line, h.line), line_espn = coalesce(d.line_espn, h.line),
    length = coalesce(d.length, h.length), length_espn = coalesce(d.length_espn, h.length),
    ll_source = CASE WHEN h.line IS NOT NULL OR h.length IS NOT NULL THEN 'espn' ELSE d.ll_source END,
    shot = coalesce(d.shot, h.shot), shot_espn = coalesce(d.shot_espn, h.shot),
    shot_source = CASE WHEN h.shot IS NOT NULL THEN 'espn' ELSE d.shot_source END,
    shot_family = coalesce(d.shot_family, shot_family(h.shot)),
    in_control = coalesce(d.in_control, h.in_control),
    wagon_x = CASE WHEN h.wagon IS NOT NULL THEN h.wagon.x ELSE d.wagon_x END,
    wagon_y = CASE WHEN h.wagon IS NOT NULL THEN h.wagon.y ELSE d.wagon_y END,
    wagon_zone = CASE WHEN h.wagon IS NOT NULL THEN h.wagon.zone ELSE d.wagon_zone END
FROM out.analytics.odi_historical_delivery_links h
WHERE (d.match_id, d.innings_no, d.innings_delivery_seq) = (h.match_id, h.innings_no, h.innings_delivery_seq);
