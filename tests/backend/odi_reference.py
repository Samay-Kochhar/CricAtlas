from backend.app.db.repository import AnalyticsRepository


def bowler_economy(repository: AnalyticsRepository, bowler: str, first: int, last: int):
    runs, balls = repository._fetchone(
        """
        SELECT sum(CAST(bowlruns AS INTEGER)), count(*) FILTER (WHERE wide = '0' AND noball = '0')
        FROM analytics.deliveries_v1
        WHERE bowl = ? AND CAST(over AS INTEGER) BETWEEN ? AND ?
        """,
        [bowler, first, last],
    )
    return runs, balls, round(6 * runs / balls, 2)


def kohli_starc_matchup(repository: AnalyticsRepository):
    return repository._fetchone(
        """
        SELECT sum(CAST(batruns AS INTEGER)) FILTER (WHERE ballfaced = '1'),
               count(*) FILTER (WHERE ballfaced = '1'),
               count(*) FILTER (WHERE out = 'True' AND p_out = p_bat
                   AND dismissal NOT IN ('not out', 'retired not out (hurt)'))
        FROM analytics.deliveries_v1
        WHERE bat = 'Virat Kohli' AND bowl = 'Mitchell Starc'
        """
    )
