"""Fetch the prepared all-format records once; never rebuild existing databases."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import duckdb

from scripts.bootstrap_data import DataBootstrapError, _download, _sha256

_LOCK = threading.Lock()
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "multiformat-download.json"
# GitHub's published Ed25519 host key, pinned for SSH over port 443.
GITHUB_HOST_KEY = "[ssh.github.com]:443 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n"
LOGGER = logging.getLogger(__name__)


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


def _download_private_repository(repository: str, archive: Path) -> dict:
    deploy_key = os.getenv("CRICATLAS_RECORDS_GIT_KEY")
    if not deploy_key or not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repository):
        raise DataBootstrapError("Set the private GitHub repository and its read-only deploy key.")
    with tempfile.TemporaryDirectory(dir=archive.parent) as checkout:
        workspace = Path(checkout)
        key_file = workspace / "deploy-key"
        key_file.touch(mode=0o600)
        key_file.write_text(deploy_key.rstrip() + "\n", encoding="utf-8")
        known_hosts = workspace / "known_hosts"
        known_hosts.write_text(GITHUB_HOST_KEY, encoding="ascii")
        source = workspace / "records"
        ssh = shlex.join([
            "ssh", "-F", "/dev/null", "-i", str(key_file), "-o", "IdentitiesOnly=yes",
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
            "-o", "ConnectTimeout=15", "-o", f"UserKnownHostsFile={known_hosts}",
        ])
        try:
            subprocess.run(
                ["git", "clone", "--quiet", "--depth", "1", "--single-branch", "--branch", "main",
                 f"ssh://git@ssh.github.com:443/{repository}.git", str(source)],
                env={**os.environ, "GIT_SSH_COMMAND": ssh, "GIT_TERMINAL_PROMPT": "0"},
                check=True, timeout=120, capture_output=True,
            )
        except FileNotFoundError:
            raise DataBootstrapError("Git is unavailable on the cricket host.") from None
        except subprocess.TimeoutExpired:
            raise DataBootstrapError("The private GitHub download timed out.") from None
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or b"").lower()
            reasons = {
                b"not found": "Git or SSH could not find the private repository or its client.",
                b"permission denied": "GitHub rejected the read-only deploy key.",
                b"host key verification failed": "SSH could not verify the GitHub host key.",
                b"connection timed out": "The host could not connect to GitHub over SSH.",
            }
            reason = next((message for pattern, message in reasons.items() if pattern in stderr), None)
            raise DataBootstrapError(reason or f"The private GitHub download stopped with Git exit code {exc.returncode}.") from None

        manifest_path = source / "manifest.json"
        if manifest_path.is_symlink():
            raise DataBootstrapError("The private cricket archive manifest must be a regular file.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        parts = manifest.get("parts")
        if not isinstance(parts, list) or not parts or any(not isinstance(part, str) for part in parts):
            raise DataBootstrapError("The private cricket archive must list its parts in order.")
        if parts != sorted(set(parts)):
            raise DataBootstrapError("The private cricket archive has duplicate or unordered parts.")
        with archive.open("wb") as write:
            for name in parts:
                if not re.fullmatch(r"records-[a-z]{2}", name):
                    raise DataBootstrapError("The private cricket archive contains an invalid part name.")
                part = source / name
                if part.is_symlink():
                    raise DataBootstrapError("The private cricket archive parts must be regular files.")
                with part.open("rb") as read:
                    shutil.copyfileobj(read, write, length=1024 * 1024)
        return manifest


def _download_archive(archive: Path, manifest_path: Path | None) -> dict:
    repository = os.getenv("CRICATLAS_RECORDS_GIT_REPOSITORY") if manifest_path is None else None
    inline = os.getenv("CRICATLAS_RECORDS_MANIFEST_JSON") if manifest_path is None else None
    if repository:
        try:
            manifest = _download_private_repository(repository, archive)
            manifest["private_github_source"] = True
            return manifest
        except (DataBootstrapError, OSError, ValueError) as exc:
            if not inline:
                raise
            LOGGER.warning("The private GitHub download failed. Use the configured backup instead. %s", exc)
    if inline:
        try:
            manifest = json.loads(inline)
            source_url = manifest["url"]
            address = urlsplit(source_url)
            if address.scheme != "https" or not address.hostname:
                raise ValueError
        except (TypeError, KeyError, ValueError):
            raise DataBootstrapError("The private cricket download manifest is invalid.") from None
    else:
        manifest_path = manifest_path or Path(os.getenv("CRICATLAS_RECORDS_MANIFEST") or MANIFEST)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_url = urljoin(manifest_path.resolve().as_uri(), manifest["url"])
    try:
        _download(source_url, archive)
    except DataBootstrapError:
        if inline:
            raise DataBootstrapError("The private cricket download failed.") from None
        raise
    return manifest


def ensure_multiformat_database(db_path: Path, manifest_path: Path | None = None) -> Path:
    """Reuse existing records, or verify and atomically place a downloaded copy."""
    if db_path.is_file():
        return db_path
    with _LOCK:
        if db_path.is_file():
            return db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cricatlas-records-", dir=db_path.parent) as work:
            archive = Path(work) / "records.gz"
            prepared = Path(work) / "records.duckdb"
            manifest = _download_archive(archive, manifest_path)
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
                if manifest.get("private_github_source"):
                    LOGGER.warning("Installed and checked the cricket database from the private GitHub repository.")
        return db_path
