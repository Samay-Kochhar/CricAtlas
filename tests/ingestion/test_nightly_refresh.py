from __future__ import annotations

import gzip
import json
import zipfile
from argparse import Namespace

import duckdb
import pytest

from ingestion.app.multiformat import refresh


def archive(path, content, *, compression):
    with zipfile.ZipFile(path, "w", compression=compression) as output:
        output.writestr("123.json", content)


def test_cricsheet_correction_changes_fingerprint_with_same_match_id(tmp_path):
    original = tmp_path / "original.zip"
    repacked = tmp_path / "repacked.zip"
    corrected = tmp_path / "corrected.zip"
    archive(original, '{"runs": 1}', compression=zipfile.ZIP_STORED)
    archive(repacked, '{"runs": 1}', compression=zipfile.ZIP_DEFLATED)
    archive(corrected, '{"runs": 4}', compression=zipfile.ZIP_DEFLATED)

    assert refresh._cricsheet_hash(original) == refresh._cricsheet_hash(repacked)
    assert refresh._cricsheet_hash(original) != refresh._cricsheet_hash(corrected)


def test_tigzig_fingerprint_ignores_row_order_but_detects_a_correction(tmp_path):
    original = tmp_path / "reference.duckdb"
    reordered = tmp_path / "reordered.duckdb"
    for path, rows in [(original, "(1, 4), (2, 1)"), (reordered, "(2, 1), (1, 4)")]:
        with duckdb.connect(str(path)) as conn:
            conn.execute(f"CREATE TABLE ball_by_ball AS SELECT * FROM (VALUES {rows}) t(match_id, runs)")
            conn.execute("CREATE TABLE match_info AS SELECT 1 AS match_id")

    assert refresh._tigzig_hash(original) == refresh._tigzig_hash(reordered)
    with duckdb.connect(str(reordered)) as conn:
        conn.execute("UPDATE ball_by_ball SET runs = 6 WHERE match_id = 1")
    assert refresh._tigzig_hash(original) != refresh._tigzig_hash(reordered)


@pytest.fixture
def local_refresh(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    baseline = tmp_path / "baseline.duckdb"
    baseline.write_bytes(b"last published dataset")
    args = Namespace(
        output=tmp_path / "output",
        line_length_dir=inputs,
        odi_db=inputs / "odi_analytics.duckdb",
        baseline_db=baseline,
        keep_local=True,
    )
    for name in (*refresh.PRIVATE_FILES, "odi_analytics.duckdb"):
        (inputs / name).write_text(name)
    public = {"cricsheet": "match data v1", "tigzig": "reference data v1"}
    monkeypatch.setattr(refresh, "fetch_public_sources", lambda _: public.copy())
    monkeypatch.setattr(refresh, "_check_retention", lambda *_: None)
    monkeypatch.setattr(refresh, "_build_fingerprint", lambda: "build v1")
    builds = []

    def build(data, scratch):
        new = f"verified dataset {len(builds) + 1}".encode()
        (data / refresh.DATABASE).write_bytes(new)
        builds.append(new)

    monkeypatch.setattr(refresh, "_build", build)

    def invoke():
        scratch = tmp_path / f"scratch-{len(list(tmp_path.glob('scratch-*')))}"
        refresh._refresh(args, scratch)

    return args, public, builds, invoke


def test_unchanged_sources_skip_build_and_a_correction_preserves_old_version(local_refresh):
    args, public, builds, invoke = local_refresh
    invoke()
    pointer = args.output / "current.json"
    old = json.loads(pointer.read_text())
    invoke()
    assert len(builds) == 1
    assert json.loads(pointer.read_text()) == old

    public["cricsheet"] = "corrected match data, same match date"
    invoke()
    new = json.loads(pointer.read_text())
    assert new["version"] != old["version"]
    assert (args.output / old["database_url"]).read_bytes() == builds[0]
    assert (args.output / new["database_url"]).read_bytes() == builds[1]
    assert gzip.decompress((args.output / new["url"]).read_bytes()) == builds[1]
    assert refresh._sha256(args.output / new["database_url"]) == new["database_sha256"]
    assert refresh._sha256(args.output / new["url"]) == new["sha256"]


def test_failed_checks_leave_current_pointer_and_old_assets_in_place(local_refresh, monkeypatch):
    args, public, _, invoke = local_refresh
    invoke()
    pointer = args.output / "current.json"
    original = pointer.read_bytes()
    old = json.loads(original)
    public["tigzig"] = "updated cross-check input"

    def fail(*_):
        raise refresh.RefreshError("validation failed")

    monkeypatch.setattr(refresh, "_build", fail)
    with pytest.raises(refresh.RefreshError, match="validation failed"):
        invoke()
    assert pointer.read_bytes() == original
    assert (args.output / old["database_url"]).is_file()
    assert [entry.name for entry in (args.output / "versions").iterdir()] == [old["version"]]


def test_interrupted_pointer_update_leaves_current_version_readable(local_refresh, monkeypatch):
    args, public, builds, invoke = local_refresh
    invoke()
    pointer = args.output / "current.json"
    original = pointer.read_bytes()
    public["cricsheet"] = "new inputs"
    write_json = refresh._write_json

    def fail_pointer(path, value):
        if path == pointer:
            raise OSError("interrupted before switching current version")
        write_json(path, value)

    monkeypatch.setattr(refresh, "_write_json", fail_pointer)
    with pytest.raises(OSError, match="interrupted"):
        invoke()

    assert pointer.read_bytes() == original
    old_database = args.output / json.loads(original)["database_url"]
    assert old_database.read_bytes() == builds[0]


def test_missing_line_length_input_stops_before_build(local_refresh):
    args, _, builds, invoke = local_refresh
    (args.line_length_dir / "odata_full.csv").unlink()

    with pytest.raises(refresh.RefreshError, match="Missing regular input file odata_full.csv"):
        invoke()
    assert builds == []
    assert not (args.output / "current.json").exists()


def test_edited_line_length_snapshot_rebuilds_with_unchanged_public_inputs(local_refresh):
    args, _, builds, invoke = local_refresh
    invoke()
    (args.line_length_dir / "aucb_bbb.csv").write_text("corrected enrichment")
    invoke()
    assert len(builds) == 2


def test_changed_inputs_do_not_replace_a_corrupt_baseline(local_refresh):
    args, public, builds, invoke = local_refresh
    invoke()
    pointer = args.output / "current.json"
    original = pointer.read_bytes()
    (args.output / json.loads(original)["url"]).write_text("truncated")
    public["cricsheet"] = "new inputs"

    with pytest.raises(refresh.RefreshError, match="failed its checksum"):
        invoke()
    assert len(builds) == 1
    assert pointer.read_bytes() == original


def test_dry_run_checks_data_without_selecting_a_version(local_refresh):
    args, _, builds, invoke = local_refresh
    args.keep_local = False
    invoke()
    assert len(builds) == 1
    assert not (args.output / "current.json").exists()


def make_database(path, *, match="1", format_name="ODI", include_line=True):
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE SCHEMA analytics")
        conn.execute("CREATE TABLE analytics.matches (match_id VARCHAR, score_source VARCHAR)")
        conn.execute("INSERT INTO analytics.matches VALUES (?, 'cricsheet')", [match])
        conn.execute(
            """
            CREATE TABLE analytics.deliveries
                (match_id VARCHAR, format VARCHAR, gender VARCHAR, year INTEGER,
                 ll_source VARCHAR, length VARCHAR, line VARCHAR)
            """
        )
        conn.execute(
            "INSERT INTO analytics.deliveries VALUES (?, ?, 'male', 2025, ?, ?, NULL)",
            [match, format_name, "aucb" if include_line else None, "FULL" if include_line else None],
        )


@pytest.mark.parametrize(
    ("match", "include_line", "failure"),
    [("2", True, "lost 1 Cricsheet matches"), ("1", False, "lost line and length coverage")],
)
def test_candidate_retention_checks_use_actual_database_rows(tmp_path, match, include_line, failure):
    baseline = tmp_path / "baseline.duckdb"
    candidate = tmp_path / "candidate.duckdb"
    make_database(baseline)
    make_database(candidate, match=match, include_line=include_line)
    with pytest.raises(refresh.RefreshError, match=failure):
        refresh._check_retention(candidate, baseline)


@pytest.mark.parametrize("include_line", [True, False])
def test_reviewed_format_change_keeps_its_own_line_length_records(tmp_path, include_line):
    baseline = tmp_path / "baseline.duckdb"
    candidate = tmp_path / "candidate.duckdb"
    match = "1450703"
    make_database(baseline, match=match, format_name="List A (other international)")
    make_database(candidate, match=match, include_line=include_line)
    if include_line:
        refresh._check_retention(candidate, baseline)
    else:
        with pytest.raises(refresh.RefreshError, match="lost line and length coverage"):
            refresh._check_retention(candidate, baseline)


def test_refresh_requires_all_archive_matches_and_keeps_reviewed_scorecards(tmp_path):
    baseline, candidate, downloaded = (
        tmp_path / "baseline.duckdb", tmp_path / "candidate.duckdb", tmp_path / "archive.zip"
    )
    make_database(baseline)
    make_database(candidate)
    with duckdb.connect(str(baseline)) as conn:
        conn.execute("CREATE TABLE analytics.reviewed_batting_scorecards AS SELECT 141 AS matches")
    archive(downloaded, "{}", compression=zipfile.ZIP_STORED)
    with pytest.raises(refresh.RefreshError, match="lacks 1 matches"):
        refresh._check_retention(candidate, baseline, downloaded)
    with duckdb.connect(str(candidate)) as conn:
        conn.execute("INSERT INTO analytics.matches VALUES ('123', 'cricsheet')")
    refresh._check_retention(candidate, baseline, downloaded)
    with duckdb.connect(str(candidate), read_only=True) as conn:
        assert conn.execute("SELECT matches FROM analytics.reviewed_batting_scorecards").fetchone() == (141,)
