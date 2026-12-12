"""Compare disputed ODI innings against published ESPN scorecard totals."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.compare_odi_stores import checked_file, checked_output


SOURCE = "https://site.api.espn.com/apis/site/v2/sports/cricket/8048/summary?event="
TEAM_ALIASES = {
    "usa": "unitedstatesofamerica",
    "unitedstates": "unitedstatesofamerica",
    "iccworldxi": "worldxi",
}


def team_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.casefold())
    return TEAM_ALIASES.get(key, key)


def read_scorecard(match_id: str, played: str, teams: set[str]) -> dict[tuple[int, str], int]:
    request = Request(SOURCE + match_id, headers={"Accept": "application/json"})
    with urlopen(request, timeout=12) as response:
        payload = json.load(response)
    header = payload["header"]
    competition, = header["competitions"]
    if str(header["id"]) != match_id or str(competition["id"]) != match_id:
        raise ValueError("the scorecard returned a different match ID")
    if competition["date"][:10] != played:
        raise ValueError("the scorecard date differs")
    competitors = competition["competitors"]
    if {team_key(row["team"]["name"]) for row in competitors} != teams:
        raise ValueError("the scorecard teams differ")
    # ESPN includes a zero placeholder for the team that did not bat in an
    # innings. Leave a zero or an absent total for manual review.
    runs = {}
    seen_periods = set()
    for row in competitors:
        team = team_key(row["team"]["name"])
        for innings in row.get("linescores", []):
            period = int(innings["period"])
            total = int(innings.get("runs") or 0)
            if period not in (1, 2) or total <= 0:
                continue
            if period in seen_periods:
                raise ValueError("the scorecard has two totals for one innings")
            seen_periods.add(period)
            runs[period, team] = total
    return runs


def check_match(item: tuple[str, list[dict]]) -> list[dict]:
    match_id, rows = item
    first = rows[0]
    scorecard_error = ""
    try:
        # Limit the rate even when both workers receive a fast response.
        time.sleep(0.65)
        runs = read_scorecard(match_id, first["match_date"], {team_key(first[key]) for key in ("team_a", "team_b")})
    except (HTTPError, URLError, TimeoutError, IncompleteRead, ValueError, KeyError) as exc:
        scorecard_error = str(exc)
        runs = {}
    results = []
    for row in rows:
        if row["old_team_runs"] == row["new_team_runs"]:
            continue
        official = runs.get((int(row["innings_no"]), team_key(row["batting_team"])))
        old_matches = official is not None and str(official) == row["old_team_runs"]
        shared_matches = official is not None and str(official) == row["new_team_runs"]
        reason = "unverified"
        if official is not None:
            reason = "shared" if shared_matches else "old" if old_matches else "neither"
        results.append({
            "match": match_id, "date": row["match_date"], "innings": row["innings_no"],
            "team": row["batting_team"], "old": row["old_team_runs"], "shared": row["new_team_runs"],
            "published": official, "agrees_with": reason, "source": SOURCE + match_id,
            "error": scorecard_error or ("innings total unavailable" if official is None else ""),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue the same comparison from a partial report.")
    args = parser.parse_args()
    matches = defaultdict(list)
    with checked_file(args.comparison).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["old_team_runs"] != row["new_team_runs"] and row["new_id"].isdigit():
                matches[row["new_id"]].append(row)
    output = checked_output(args.output)
    summary = Counter()
    remaining = dict(matches)
    if args.resume and output.exists():
        completed = defaultdict(list)
        with output.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                completed[row["match"]].append(row)
        for match_id, rows in completed.items():
            fingerprint = {(r["innings"], r["team"], r["old"], r["shared"]) for r in rows}
            expected = {(r["innings_no"], r["batting_team"], r["old_team_runs"], r["new_team_runs"])
                        for r in matches[match_id]}
            if len(fingerprint) != len(rows) or fingerprint != expected:
                parser.error("The earlier report does not match the selected comparison.")
            summary.update(r["agrees_with"] for r in rows)
            remaining.pop(match_id)
    count_completed = len(matches) - len(remaining)
    mode = "a" if args.resume else "w"
    with output.open(mode, encoding="utf-8") as file, ThreadPoolExecutor(max_workers=2) as pool:
        for index, rows in enumerate(pool.map(check_match, remaining.items()), count_completed + 1):
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary[row["agrees_with"]] += 1
            file.flush()
            if index % 20 == 0:
                print(f"Checked {index}/{len(matches)} matches", flush=True)
    print(json.dumps({"matches": len(matches), "innings": dict(summary)}), flush=True)


if __name__ == "__main__":
    main()
