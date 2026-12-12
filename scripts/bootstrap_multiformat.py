"""Fetch the prepared all-format records once; never rebuild existing databases."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import duckdb

from scripts.bootstrap_data import DataBootstrapError, _download, _sha256

_LOCK = threading.Lock()
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "multiformat-download.json"


def check_multiformat_database(db_path: Path) -> None:
    with duckdb.connect(str(db_path), read_only=True) as connection:
        for table, field in (
            ("coverage_summary", "format"),
            ("deliveries", "match_id"),
            ("deliveries_v1", "p_match"),
            ("player_lookup", "player_name"),
        ):
            if connection.execute(f"SELECT {field} FROM analytics.{table} LIMIT 1").fetchone() is None:
                raise DataBootstrapError(f"The prepared cricket records have no rows in {table}.")


def ensure_multiformat_database(db_path: Path, manifest_path: Path | None = None) -> Path:
    """Reuse existing records, or verify and atomically place a downloaded copy."""
    if db_path.is_file():
        return db_path
    with _LOCK:
        if db_path.is_file():
            return db_path
        inline = os.getenv("CRICATLAS_RECORDS_MANIFEST_JSON") if manifest_path is None else None
        if inline:
            try:
                manifest = json.loads(inline)
                source_url = manifest["url"]
                if urlsplit(source_url).scheme != "https" or not urlsplit(source_url).hostname:
                    raise ValueError
            except (TypeError, KeyError, ValueError):
                raise DataBootstrapError("The private cricket download manifest is invalid.") from None
        else:
            manifest_path = manifest_path or Path(os.getenv("CRICATLAS_RECORDS_MANIFEST") or MANIFEST)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source_url = urljoin(manifest_path.resolve().as_uri(), manifest["url"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cricatlas-records-", dir=db_path.parent) as work:
            archive = Path(work) / "records.gz"
            prepared = Path(work) / "records.duckdb"
            try:
                _download(source_url, archive)
            except DataBootstrapError:
                if inline:
                    raise DataBootstrapError("The private cricket download failed.") from None
                raise
            if _sha256(archive) != manifest["sha256"]:
                raise DataBootstrapError("The cricket records download was incomplete or changed. Please retry.")
            with gzip.open(archive, "rb") as source, prepared.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if prepared.stat().st_size != manifest["database_bytes"]:
                raise DataBootstrapError("The cricket records file has an unexpected size. Please retry.")
            check_multiformat_database(prepared)
            # Another process may have finished while this one was downloading.
            if not db_path.exists():
                os.replace(prepared, db_path)
        return db_path
