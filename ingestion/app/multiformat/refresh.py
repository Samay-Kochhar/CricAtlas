"""Check public cricket sources and stage validated versions on a private disk."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from uuid import uuid4

from ingestion.app.multiformat.reviewed_fixtures import NEPAL_USA_LEAGUE_TWO_ODI
from scripts.bootstrap_data import _download, _sha256

ROOT = Path(__file__).resolve().parents[3]
DATABASE = "cricket_all.duckdb"
ARCHIVE = f"{DATABASE}.gz"
PUBLIC_URLS = {
    "cricsheet": "https://cricsheet.org/downloads/all_json.zip",
    "people": "https://cricsheet.org/register/people.csv",
    "names": "https://cricsheet.org/register/names.csv",
    "tigzig": "https://api.tigzig.com/cricket/v1/download/cricket_all_tables.duckdb.zip",
}
PRIVATE_FILES = ("aucb_bbb.csv", "odata_full.csv")
VERSION_PATTERN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}")


class RefreshError(RuntimeError):
    """The candidate cannot safely replace the current records."""


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            target.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
            target.flush()
            os.fsync(target.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _cricsheet_hash(path: Path) -> str:
    """Hash match contents and IDs, ignoring ZIP timestamps and compression."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        matches = sorted(name for name in archive.namelist() if name.endswith(".json"))
        if not matches or len(matches) != len(set(matches)):
            raise RefreshError("Cricsheet returned an empty archive or duplicate match files.")
        for name in matches:
            with archive.open(name) as entry:
                digest.update(name.encode() + b"\0" + hashlib.file_digest(entry, "sha256").digest())
    return digest.hexdigest()


def _tigzig_hash(path: Path) -> str:
    # TigZig regenerates the database archive on its own schedule. Ignore storage
    # order and compression while detecting edits to existing delivery and match rows.
    import duckdb

    tables = ("ball_by_ball", "match_info")
    with duckdb.connect(str(path), read_only=True, config={"enable_external_access": "false"}) as conn:
        counts = [
            conn.execute(f"SELECT count(*), sum(hash(t)) FROM {table} AS t").fetchone()
            for table in tables
        ]
    if any(not count for count, _ in counts):
        raise RefreshError("TigZig returned an empty delivery or match table.")
    return hashlib.sha256(json.dumps(counts).encode()).hexdigest()


def fetch_public_sources(sources: Path) -> dict[str, str]:
    cricsheet = sources / "cricsheet"
    tigzig = sources / "tigzig"
    cricsheet.mkdir(parents=True)
    tigzig.mkdir()
    matches = cricsheet / "all_json.zip"
    people = cricsheet / "people.csv"
    names = cricsheet / "names.csv"
    reference = tigzig / "cricket_all_tables.duckdb"

    _download(PUBLIC_URLS["cricsheet"], matches)
    if not zipfile.is_zipfile(matches):
        raise RefreshError("Cricsheet returned a page or incomplete download instead of its match ZIP. The previous database is still selected.")
    match_hash = _cricsheet_hash(matches)
    for key, path, required in [
        ("people", people, {"identifier", "name", "unique_name", "key_cricinfo"}),
        ("names", names, {"identifier", "name"}),
    ]:
        _download(PUBLIC_URLS[key], path)
        with path.open(encoding="utf-8-sig") as file:
            header = set(file.readline().strip().split(","))
            if not required <= header or not file.readline():
                raise RefreshError(f"Cricsheet returned an invalid {key} register.")

    archive_path = tigzig / "download.zip"
    _download(PUBLIC_URLS["tigzig"], archive_path)
    if not zipfile.is_zipfile(archive_path):
        raise RefreshError("TigZig did not return a valid cricket ZIP. The previous database is still selected.")
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(reference.name) as source, reference.open("wb") as target:
            shutil.copyfileobj(source, target)
    archive_path.unlink()
    return {
        "cricsheet": match_hash,
        "people": _sha256(people),
        "names": _sha256(names),
        "tigzig": _tigzig_hash(reference),
    }


def _private_inputs(data: Path, line_length_dir: Path, odi_db: Path) -> dict[str, str]:
    inputs = [(data / "sources" / name, line_length_dir / name) for name in PRIVATE_FILES]
    inputs.append((data / "odi_analytics.duckdb", odi_db))
    fingerprints = {}
    for target, source in inputs:
        if source.is_symlink() or not source.is_file() or source.stat().st_size == 0:
            raise RefreshError(f"Missing regular input file {target.name}. The enrichment build requires all three inputs.")
        # Copy first, then hash the exact bytes that the build will read.
        shutil.copyfile(source, target)
        fingerprints[target.name] = _sha256(target)
    return fingerprints


def _build_fingerprint() -> str:
    inputs = {path.name: _sha256(path) for path in Path(__file__).parent.glob("*.py")}
    for name in ("reviewed_odi_fields.sql", "reviewed_odi_scorecards.sql", "shared_odi_projection.sql", "derived_views.sql"):
        inputs[name] = _sha256(ROOT / "ingestion" / "sql" / name)
    for package in ("duckdb", "pyarrow"):
        inputs[package] = package_version(package)
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _build(data: Path, scratch: Path) -> None:
    # Build diagnostics can contain source data. Keep them on the private runner.
    with (scratch / "build.log").open("wb") as log:
        process = subprocess.run(
            [sys.executable, "-m", "ingestion.app.multiformat.build"],
            cwd=ROOT,
            env={
                **os.environ,
                "CRICATLAS_BUILD_DATA_DIR": str(data),
                "CRICATLAS_BUILD_DOCS_DIR": str(scratch / "docs"),
            },
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        report = scratch / "docs" / "data-validation.md"
        failed = []
        if report.is_file():
            failed = [
                line.split("|")[3].strip()
                for line in report.read_text().splitlines()
                if line.startswith("| FAIL |")
            ]
        detail = f" Failed checks: {', '.join(failed)}." if failed else ""
        raise RefreshError("The existing cricket build or its validation checks failed." + detail)


def _check_retention(candidate: Path, baseline: Path, archive: Path | None = None) -> None:
    """Catch missing history and enrichment even if a partial build is internally valid."""
    import duckdb

    old_path = str(baseline).replace("'", "''")
    with duckdb.connect(str(candidate), read_only=archive is None) as conn:
        conn.execute(f"ATTACH '{old_path}' AS previous (READ_ONLY)")
        removed = conn.execute(
            """
            SELECT count(*) FROM (
                SELECT match_id FROM previous.analytics.matches WHERE score_source = 'cricsheet'
                EXCEPT
                SELECT match_id FROM analytics.matches WHERE score_source = 'cricsheet'
            )
            """
        ).fetchone()[0]
        if removed:
            raise RefreshError(f"The candidate lost {removed:,} Cricsheet matches. Review source removals before replacing the baseline.")

        for database in ("previous.analytics", "analytics"):
            if not conn.execute(f"SELECT EXISTS (SELECT 1 FROM {database}.deliveries)").fetchone()[0]:
                raise RefreshError("The baseline or candidate database has no deliveries.")

        conn.execute(
            "CREATE TEMP TABLE reviewed_format_correction AS SELECT ? AS match_id",
            [NEPAL_USA_LEAGUE_TWO_ODI],
        )
        # Compare the corrected fixture on its own. Its data must survive the
        # move to ODI even when the new ODI group has ample coverage.
        missing = conn.execute(
            """
            WITH old AS (
                SELECT CASE WHEN c.match_id IS NOT NULL AND d.format = 'List A (other international)'
                            THEN 'ODI' ELSE d.format END AS format,
                       coalesce(c.match_id, '') AS fixture,
                       gender, year, ll_source, count(line) AS lines, count(length) AS lengths
                FROM previous.analytics.deliveries d LEFT JOIN reviewed_format_correction c USING (match_id)
                WHERE length IS NOT NULL OR line IS NOT NULL GROUP BY ALL
            ), new AS (
                SELECT format, coalesce(c.match_id, '') AS fixture,
                       gender, year, ll_source, count(line) AS lines, count(length) AS lengths
                FROM analytics.deliveries d LEFT JOIN reviewed_format_correction c USING (match_id)
                WHERE length IS NOT NULL OR line IS NOT NULL GROUP BY ALL
            )
            SELECT count(*) FROM old LEFT JOIN new USING (format, fixture, gender, year, ll_source)
            WHERE coalesce(new.lines, 0) < old.lines * 0.99
               OR coalesce(new.lengths, 0) < old.lengths * 0.99
            """
        ).fetchone()[0]
        if missing:
            raise RefreshError(f"The candidate lost line and length coverage in {missing:,} historical groups.")


        if archive is not None:
            with zipfile.ZipFile(archive) as source:
                expected = {Path(name).stem for name in source.namelist() if name.endswith(".json")}
            retained = {row[0] for row in conn.execute(
                "SELECT DISTINCT match_id FROM analytics.matches WHERE score_source = 'cricsheet'"
            ).fetchall()}
            missing = expected - retained
            if missing:
                raise RefreshError(f"The candidate lacks {len(missing):,} matches from the Cricsheet archive.")
            if conn.execute("""
                SELECT 1 FROM information_schema.tables
                WHERE table_catalog = 'previous' AND table_schema = 'analytics'
                  AND table_name = 'reviewed_batting_scorecards'
            """).fetchone():
                conn.execute("""
                    CREATE TABLE analytics.reviewed_batting_scorecards AS
                    SELECT * FROM previous.analytics.reviewed_batting_scorecards
                """)


def _current_version(pointer: Path, current: dict) -> Path:
    version = current.get("version", "")
    if not VERSION_PATTERN.fullmatch(version):
        raise RefreshError("The current dataset pointer has an invalid version.")
    directory = pointer.parent / "versions" / version
    for name, checksum in [(DATABASE, "database_sha256"), (ARCHIVE, "sha256")]:
        asset = directory / name
        if not asset.is_file() or _sha256(asset) != current[checksum]:
            raise RefreshError("The current dataset failed its checksum. Restore it before refreshing.")
    return directory / DATABASE


def _publish(candidate: Path, current: Path, public_hashes: dict, fingerprint: str) -> None:
    """Make both assets available before atomically selecting the new version."""
    versions = current.parent / "versions"
    versions.mkdir(exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=versions) as work:
        staging = Path(work)
        unpacked = staging / DATABASE
        shutil.copyfile(candidate, unpacked)
        compressed = staging / ARCHIVE
        with unpacked.open("rb") as source, gzip.open(compressed, "wb", compresslevel=3) as target:
            shutil.copyfileobj(source, target)
        manifest = {
            "manifest_version": 1,
            "version": version,
            "url": f"versions/{version}/{ARCHIVE}",
            "sha256": _sha256(compressed),
            "compressed_bytes": compressed.stat().st_size,
            "database_url": f"versions/{version}/{DATABASE}",
            "database_sha256": _sha256(unpacked),
            "database_bytes": unpacked.stat().st_size,
            "public_sources": public_hashes,
            "build_fingerprint": fingerprint,
        }
        _write_json(staging / "manifest.json", manifest)
        os.rename(staging, versions / version)
        _write_json(current, manifest)


def _refresh(args, scratch: Path) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    current = output / "current.json"
    with (output / ".refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = _read_json(current)
        baseline = _current_version(current, previous) if previous else args.baseline_db
        if baseline is None or baseline.is_symlink() or not baseline.is_file():
            raise RefreshError("The first refresh requires a verified last-good database via --baseline-db.")
        data = scratch / "data"
        (data / "sources").mkdir(parents=True)
        private = _private_inputs(data, args.line_length_dir, args.odi_db)
        public = fetch_public_sources(data / "sources")
        combined = {"public": public, "private": private, "build": _build_fingerprint()}
        fingerprint = hashlib.sha256(json.dumps(combined, sort_keys=True).encode()).hexdigest()
        if previous and previous.get("build_fingerprint") == fingerprint:
            print("Cricket inputs are unchanged. The current version stays in place.")
            return
        _build(data, scratch)
        candidate = data / DATABASE
        _check_retention(candidate, baseline, data / "sources" / "cricsheet" / "all_json.zip")
        if args.keep_local:
            _publish(candidate, current, public, fingerprint)
            print("The validated cricket version is current in the private output directory.")
        else:
            print("The cricket build and history checks passed in dry-run mode.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="Compare and record fingerprints of public downloads only")
    probe.add_argument("--state", type=Path, required=True)
    refresh = commands.add_parser("refresh", help="Rebuild and check a candidate on a private disk")
    refresh.add_argument("--line-length-dir", type=Path, required=True)
    refresh.add_argument("--odi-db", type=Path, required=True)
    refresh.add_argument("--baseline-db", type=Path)
    refresh.add_argument("--output", type=Path, required=True)
    refresh.add_argument("--keep-local", action="store_true", help="Select the validated version in the private output directory")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="cricatlas-refresh-") as work:
            scratch = Path(work)
            if args.command == "probe":
                fingerprints = fetch_public_sources(scratch / "sources")
                previous = _read_json(args.state)
                changed = sorted(
                    name for name, digest in fingerprints.items()
                    if not previous or previous.get(name) != digest
                )
                print("Changed public inputs: " + ", ".join(changed) if changed else "Public cricket inputs are unchanged.")
                args.state.parent.mkdir(parents=True, exist_ok=True)
                _write_json(args.state, fingerprints)
            else:
                _refresh(args, scratch)
    except RefreshError as exc:
        parser.exit(1, f"{exc}\n")
    except Exception as exc:
        if args.command == "refresh":
            # Errors from malformed private inputs can include raw rows or paths.
            parser.exit(1, f"Cricket refresh stopped ({type(exc).__name__}). No version was selected.\n")
        raise


if __name__ == "__main__":
    main()
