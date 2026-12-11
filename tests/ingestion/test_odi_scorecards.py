import io
import json

import duckdb
import pytest

from ingestion.app.multiformat.publish import SQL_DIR
from scripts import check_odi_scorecards as scorecards


def published_match(match_id):
    return {
        "header": {
            "id": match_id,
            "competitions": [{
                "id": match_id,
                "date": "2024-08-21T09:00Z",
                "competitors": [
                    {"team": {"name": "Netherlands"}, "linescores": [
                        {"period": 1, "runs": 206}, {"period": 2, "runs": 0},
                    ]},
                    {"team": {"name": "U.S.A."}, "linescores": [
                        {"period": 1, "runs": 0}, {"period": 2, "runs": 179},
                    ]},
                ],
            }],
        }
    }


def test_published_innings_ignore_the_non_batting_side(monkeypatch):
    data = published_match("1445039")
    monkeypatch.setattr(scorecards, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(data).encode()))

    assert scorecards.read_scorecard("1445039", "2024-08-21", {"netherlands", "unitedstatesofamerica"}) == {
        (1, "netherlands"): 206,
        (2, "unitedstatesofamerica"): 179,
    }


def test_another_matches_scorecard_cannot_confirm_a_total(monkeypatch):
    data = published_match("1445039")
    monkeypatch.setattr(scorecards, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(data).encode()))

    with pytest.raises(ValueError, match="different match ID"):
        scorecards.read_scorecard("1445040", "2024-08-21", {"netherlands", "unitedstatesofamerica"})


def test_verified_scores_remain_until_both_innings_match_the_deliveries():
    sql = (SQL_DIR / "reviewed_odi_scorecards.sql").read_text(encoding="utf-8")
    with duckdb.connect() as conn:
        conn.execute("CREATE SCHEMA analytics")
        conn.execute("""
            CREATE TABLE analytics.deliveries AS
            SELECT '408627' AS match_id, 1 AS innings_no, 'Ireland' AS batting_team,
                   i AS innings_delivery_seq, i <= 205 AS is_legal,
                   1 AS runs_total, i <= 9 AS is_wicket,
                   NULL::VARCHAR AS wicket2_kind, false AS is_super_over
            FROM range(1, 206) t(i)
        """)
        conn.execute(sql)
        assert conn.execute(
            "SELECT count(*) FROM analytics.reviewed_odi_scorecards WHERE match_id = '408627'"
        ).fetchone() == (2,)

        conn.execute("""
            INSERT INTO analytics.deliveries
            SELECT '408627', 1, 'Ireland', i, true, 0, false, NULL, false
            FROM range(206, 301) t(i)
            UNION ALL
            SELECT '408627', 2, 'Scotland', i, true, (i <= 109)::INTEGER, i <= 10, NULL, false
            FROM range(1, 244) t(i)
        """)
        conn.execute(sql)
        assert conn.execute("SELECT count(*) FROM analytics.reviewed_odi_scorecards").fetchone() == (8,)

        conn.execute("""
            UPDATE analytics.deliveries SET innings_delivery_seq = 242
            WHERE innings_no = 2 AND innings_delivery_seq = 243
        """)
        conn.execute(sql)
        assert conn.execute("SELECT count(*) FROM analytics.reviewed_odi_scorecards").fetchone() == (10,)
