import io
import json

import pytest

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
