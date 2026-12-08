-- Build the table the existing men's ODI reader expects from the checked
-- all-format records. The original ODI delivery file is never queried here.
CREATE OR REPLACE TABLE analytics.deliveries_v1 AS
WITH deliveries AS (
    SELECT d.*,
           coalesce(b.cricinfo_id, d.batter_id) AS batting_id,
           coalesce(q.cricinfo_id, d.bowler_id) AS bowling_id,
           coalesce(p.cricinfo_id, d.player_out_id) AS dismissed_id,
           coalesce(p2.cricinfo_id, d.player_out2_id) AS dismissed2_id,
           coalesce(p2_name.name, p2.unique_name, d.player_out2) AS dismissed2_name,
           coalesce(b_name.name, b.unique_name, d.batter) AS batting_name,
           coalesce(q_name.name, q.unique_name, d.bowler) AS bowling_name,
           d.runs_total - coalesce(d.byes, 0) - coalesce(d.legbyes, 0)
                        - coalesce(d.penalty, 0) AS bowler_runs,
           d.innings_no = 2 AND d.target_runs IS NOT NULL AS chase,
           CASE WHEN d.innings_no = 2 THEN
               CASE WHEN d.target_overs IS NOT NULL THEN
                   CAST(floor(d.target_overs) AS INTEGER) * m.balls_per_over
                       + CAST(round((d.target_overs - floor(d.target_overs)) * 10) AS INTEGER)
               WHEN d.target_runs IS NULL THEN NULL
               END
           ELSE m.scheduled_overs * m.balls_per_over END AS ball_limit,
           m.balls_per_over,
           CASE WHEN m.winner IS NULL AND m.result IN ('tie', 'no result') THEN '-' ELSE m.winner END AS winner,
           m.toss_winner, m.method, l.daynight, l.country, l.gmt_offset,
           l.ground AS historical_ground, l.competition AS historical_competition
    FROM analytics.deliveries d
    JOIN analytics.matches m ON d.match_id = m.match_id
    LEFT JOIN analytics.players b ON d.batter_id = b.player_id
    LEFT JOIN analytics.players q ON d.bowler_id = q.player_id
    LEFT JOIN analytics.players p ON d.player_out_id = p.player_id
    LEFT JOIN analytics.players p2 ON d.player_out2_id = p2.player_id
    LEFT JOIN analytics.odi_player_display_names b_name ON d.batter_id = b_name.player_id
    LEFT JOIN analytics.odi_player_display_names q_name ON d.bowler_id = q_name.player_id
    LEFT JOIN analytics.odi_player_display_names p2_name ON d.player_out2_id = p2_name.player_id
    LEFT JOIN analytics.odi_match_lighting l ON d.match_id = l.match_id
    WHERE d.format = 'ODI' AND d.gender = 'male' AND NOT d.is_super_over
), running AS (
    SELECT *,
           sum(runs_total) OVER innings AS innings_runs,
           count(*) FILTER (is_legal) OVER innings AS innings_balls,
           sum(CAST(is_wicket AS INTEGER) + CASE WHEN wicket2_kind IS NOT NULL
                    AND wicket2_kind NOT IN ('retired hurt', 'retired not out')
                    THEN 1 ELSE 0 END) OVER innings AS innings_wickets,
           sum(runs_batter) OVER batting AS batter_runs,
           count(*) FILTER (coalesce(wides, 0) = 0) OVER batting AS batter_balls,
           sum(bowler_runs) OVER bowling AS bowler_total,
           count(*) FILTER (is_bowler_wicket) OVER bowling AS bowler_wickets,
           count(*) FILTER (is_legal) OVER bowling AS bowler_balls
    FROM deliveries
    WINDOW
        innings AS (PARTITION BY match_id, innings_no ORDER BY innings_delivery_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
        batting AS (PARTITION BY match_id, innings_no, batting_id, batting_name ORDER BY innings_delivery_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
        bowling AS (PARTITION BY match_id, innings_no, bowling_id, bowling_name ORDER BY innings_delivery_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
SELECT match_id AS p_match,
       CAST(innings_no AS VARCHAR) AS inns, batting_name AS bat, batting_id AS p_bat,
       batting_team AS team_bat, bowling_name AS bowl, bowling_id AS p_bowl,
       bowling_team AS team_bowl,
       CAST(delivery_in_over AS VARCHAR) AS ball,
       printf('%d.%02d', over_no, delivery_in_over) AS ball_id,
       CASE WHEN runs_total = 0 THEN 'no run'
            WHEN runs_batter = 4 AND NOT non_boundary THEN 'four'
            WHEN runs_batter = 6 AND NOT non_boundary THEN 'six'
            ELSE 'run' END AS outcome,
       CAST(runs_total AS VARCHAR) AS score,
       CASE is_wicket WHEN TRUE THEN 'True' WHEN FALSE THEN 'False' END AS out,
       CASE WHEN wicket_kind = 'lbw' THEN 'leg before wicket'
            WHEN wicket_kind = 'retired hurt' THEN 'retired not out (hurt)'
            ELSE wicket_kind END AS dismissal,
       CASE WHEN is_wicket THEN dismissed_id ELSE batting_id END AS p_out,
       dismissed2_id AS p_out2, dismissed2_name AS player_out2_name, wicket2_kind AS dismissal2,
       CAST(over_no + 1 AS VARCHAR) AS over,
       CAST(coalesce(noballs, 0) AS VARCHAR) AS noball,
       CAST(coalesce(wides, 0) AS VARCHAR) AS wide,
       CAST(coalesce(byes, 0) AS VARCHAR) AS byes,
       CAST(coalesce(legbyes, 0) AS VARCHAR) AS legbyes,
       CAST(batter_runs AS VARCHAR) AS cur_bat_runs, CAST(batter_balls AS VARCHAR) AS cur_bat_bf,
       printf('%d.%d', bowler_balls // balls_per_over, bowler_balls % balls_per_over) AS cur_bowl_ovr,
       CAST(bowler_wickets AS VARCHAR) AS cur_bowl_wkts, CAST(bowler_total AS VARCHAR) AS cur_bowl_runs,
       CAST(innings_runs AS VARCHAR) AS inns_runs, CAST(innings_wickets AS VARCHAR) AS inns_wkts,
       CAST(innings_balls AS VARCHAR) AS inns_balls,
       CASE WHEN chase THEN CAST(greatest(target_runs - innings_runs, 0) AS VARCHAR) END AS inns_runs_rem,
       CAST(ball_limit - innings_balls AS VARCHAR) AS inns_balls_rem,
       CAST(round(balls_per_over * innings_runs / nullif(innings_balls, 0), 2) AS VARCHAR) AS inns_rr,
       CASE WHEN chase AND ball_limit > innings_balls THEN
           CAST(round(balls_per_over * greatest(target_runs - innings_runs, 0)
                      / (ball_limit - innings_balls), 2) AS VARCHAR)
       END AS inns_rrr,
       CASE WHEN chase THEN CAST(target_runs AS VARCHAR) END AS target,
       CAST(ball_limit AS VARCHAR) AS max_balls,
       CAST(match_date AS VARCHAR) AS date, CAST(year AS VARCHAR) AS year,
       coalesce(historical_ground,
                CASE WHEN venue = 'Lord''s' AND city = 'London' THEN 'Lord''s, London' ELSE venue END) AS ground,
       country, winner, toss_winner AS toss, coalesce(historical_competition, competition) AS competition,
       batter_hand AS bat_hand, bowler_style_code AS bowl_style, bowler_kind AS bowl_kind,
       CAST(runs_batter AS VARCHAR) AS batruns,
       CAST(CAST(coalesce(wides, 0) = 0 AS INTEGER) AS VARCHAR) AS ballfaced,
       CAST(bowler_runs AS VARCHAR) AS bowlruns,
       CASE NOT is_wicket OR dismissed_id = batting_id
           WHEN TRUE THEN 'True' WHEN FALSE THEN 'False' END AS bat_out,
       CASE WHEN method IN ('D/L', 'DLS') THEN '1' END AS rain, daynight,
       gmt_offset, CAST(wagon_x AS VARCHAR) AS wagonX,
       CAST(wagon_y AS VARCHAR) AS wagonY, CAST(wagon_zone AS VARCHAR) AS wagonZone,
       line, length, shot, CAST(CAST(in_control AS INTEGER) AS VARCHAR) AS control,
       CAST(historical_predicted_score AS VARCHAR) AS predscore,
       CAST(historical_win_probability AS VARCHAR) AS wprob
FROM running;
