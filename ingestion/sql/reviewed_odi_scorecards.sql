-- Published innings scores for matches where the original delivery records are incomplete.
-- Keep these separate from deliveries and use the full match if a later archive adds it.
CREATE OR REPLACE TABLE analytics.reviewed_odi_scorecards AS
SELECT scores.*
FROM (VALUES
    ('408627', DATE '2009-08-22', 1, 'Ireland', 205, 9, 300, 'https://www.cricketarchive.com/CricketIreland/Scorecards/247/247558.html'),
    ('408627', DATE '2009-08-22', 2, 'Scotland', 109, 10, 243, 'https://www.cricketarchive.com/CricketIreland/Scorecards/247/247558.html'),
    ('448369', DATE '2010-04-15', 1, 'Ireland', 219, 10, 300, 'https://www.cricbuzz.com/live-cricket-scorecard/3334/wi-vs-ire-only-odi-ireland-in-west-indies-odi-match'),
    ('448369', DATE '2010-04-15', 2, 'West Indies', 213, 4, 264, 'https://www.cricbuzz.com/live-cricket-scorecard/3334/wi-vs-ire-only-odi-ireland-in-west-indies-odi-match'),
    ('450376', DATE '2010-07-05', 1, 'Kenya', 233, 7, 300, 'https://www.icc-cricket.com/news/afghanistan-shows-nerves-of-steel-to-beat-kenya-by-one-wicket-off-last-ball'),
    ('450376', DATE '2010-07-05', 2, 'Afghanistan', 234, 9, 300, 'https://www.icc-cricket.com/news/afghanistan-shows-nerves-of-steel-to-beat-kenya-by-one-wicket-off-last-ball'),
    ('450105', DATE '2010-07-20', 1, 'Bangladesh', 199, 7, 180, 'https://www.cricbuzz.com/live-cricket-scorecard/3372/ban-vs-ned-only-odi-bangladesh-in-scotland-2010'),
    ('450105', DATE '2010-07-20', 2, 'Netherlands', 200, 4, 173, 'https://www.cricbuzz.com/live-cricket-scorecard/3372/ban-vs-ned-only-odi-bangladesh-in-scotland-2010'),
    ('631139', DATE '2013-07-09', 1, 'Ireland', 268, 5, 300, 'https://www.cricketeuropearchive.com/CSTATZ/IRELANDREPORTS/822.shtml'),
    ('631139', DATE '2013-07-09', 2, 'Netherlands', 268, 9, 300, 'https://www.cricketeuropearchive.com/CSTATZ/IRELANDREPORTS/822.shtml')
) AS scores(match_id, match_date, innings, batting_team, runs, wickets, legal_balls, source_url)
WHERE NOT EXISTS (SELECT 1 FROM analytics.deliveries d WHERE d.match_id = scores.match_id);
