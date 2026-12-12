import gzip
import hashlib
import json
from pathlib import Path

import duckdb
import pytest

from scripts.bootstrap_data import DataBootstrapError
from scripts.bootstrap_multiformat import ensure_multiformat_database


def download_fixture(tmp_path):
    original = tmp_path / "source.duckdb"
    with duckdb.connect(str(original)) as connection:
        connection.execute("CREATE SCHEMA analytics")
        connection.execute("CREATE TABLE analytics.coverage_summary AS SELECT 'Test' AS format, 'female' AS gender")
        connection.execute("CREATE TABLE analytics.deliveries AS SELECT 'example' AS match_id")
        connection.execute("CREATE TABLE analytics.deliveries_v1 AS SELECT 'example' AS p_match")
        connection.execute("CREATE TABLE analytics.player_lookup AS SELECT 'Virat Kohli' AS player_name")
    archive = tmp_path / "records.gz"
    archive.write_bytes(gzip.compress(original.read_bytes()))
    manifest = tmp_path / "download.json"
    manifest.write_text(json.dumps({
        "url": archive.as_uri(),
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "database_bytes": original.stat().st_size,
    }))
    return manifest, tmp_path / "website" / "cricket_all.duckdb"


def test_first_start_downloads_checked_records_and_repeat_start_reuses_them(tmp_path):
    manifest, target = download_fixture(tmp_path)
    assert ensure_multiformat_database(target, manifest) == target
    with duckdb.connect(str(target), read_only=True) as connection:
        assert connection.execute("SELECT format, gender FROM analytics.coverage_summary").fetchall() == [("Test", "female")]
    manifest.unlink()  # Page changes must work even if the download is unavailable.
    assert ensure_multiformat_database(target, manifest) == target
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("field,value,message", [
    ("sha256", "0" * 64, "incomplete or changed"),
    ("database_bytes", 1, "unexpected size"),
])
def test_bad_download_never_leaves_a_partial_database(tmp_path, field, value, message):
    manifest, target = download_fixture(tmp_path)
    metadata = json.loads(manifest.read_text())
    metadata[field] = value
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(DataBootstrapError, match=message):
        ensure_multiformat_database(target, manifest)
    assert not target.exists()
    assert not list(target.parent.iterdir())


def test_existing_database_is_never_modified(tmp_path):
    target = tmp_path / "existing.duckdb"
    target.write_bytes(b"existing records must remain untouched")
    assert ensure_multiformat_database(target, tmp_path / "absent.json") == target
    assert target.read_bytes() == b"existing records must remain untouched"


def test_host_config_installs_a_checked_private_archive(tmp_path, monkeypatch):
    manifest, target = download_fixture(tmp_path)
    metadata = json.loads(manifest.read_text())
    metadata["url"] = "https://example.test/records.gz?signature=private"
    monkeypatch.setenv("CRICATLAS_RECORDS_MANIFEST_JSON", json.dumps(metadata))

    def download(url, destination):
        assert url == metadata["url"]
        destination.write_bytes((tmp_path / "records.gz").read_bytes())

    monkeypatch.setattr("scripts.bootstrap_multiformat._download", download)
    assert ensure_multiformat_database(target) == target


def test_private_download_error_omits_signed_url(tmp_path, monkeypatch):
    monkeypatch.setenv("CRICATLAS_RECORDS_MANIFEST_JSON", '{"url":"https://example.test/?signature=private"}')

    def download(url, destination):
        raise DataBootstrapError(url)

    monkeypatch.setattr("scripts.bootstrap_multiformat._download", download)
    with pytest.raises(DataBootstrapError, match=r"^The private cricket download failed\.$"):
        ensure_multiformat_database(tmp_path / "records.duckdb")


def test_private_repository_bootstraps_the_combined_archive(tmp_path, monkeypatch):
    manifest, target = download_fixture(tmp_path)
    metadata = json.loads(manifest.read_text())
    metadata["parts"] = ["records-aa", "records-ab"]
    payload = (tmp_path / "records.gz").read_bytes()
    monkeypatch.setenv("CRICATLAS_RECORDS_GIT_REPOSITORY", "owner/private-records")
    monkeypatch.setenv("CRICATLAS_RECORDS_GIT_KEY", "private test key")

    def clone(args, **kwargs):
        assert "ssh://git@ssh.github.com:443/owner/private-records.git" in args
        assert "--depth" in args
        assert "StrictHostKeyChecking=yes" in kwargs["env"]["GIT_SSH_COMMAND"]
        checkout = Path(args[-1])
        checkout.mkdir()
        (checkout / "manifest.json").write_text(json.dumps(metadata))
        (checkout / "records-aa").write_bytes(payload[:15])
        (checkout / "records-ab").write_bytes(payload[15:])

    monkeypatch.setattr("scripts.bootstrap_multiformat.subprocess.run", clone)
    assert ensure_multiformat_database(target) == target
    assert list(target.parent.iterdir()) == [target]


def test_private_repository_uses_configured_backup_if_clone_fails(tmp_path, monkeypatch):
    manifest, target = download_fixture(tmp_path)
    metadata = json.loads(manifest.read_text())
    metadata["url"] = "https://example.test/records.gz"
    monkeypatch.setenv("CRICATLAS_RECORDS_GIT_REPOSITORY", "owner/private-records")
    monkeypatch.setenv("CRICATLAS_RECORDS_MANIFEST_JSON", json.dumps(metadata))

    def failed_clone(repository, archive):
        raise DataBootstrapError("GitHub rejected the read-only deploy key.")

    def backup(url, archive):
        assert url == metadata["url"]
        archive.write_bytes((tmp_path / "records.gz").read_bytes())

    monkeypatch.setattr("scripts.bootstrap_multiformat._download_private_repository", failed_clone)
    monkeypatch.setattr("scripts.bootstrap_multiformat._download", backup)
    assert ensure_multiformat_database(target) == target
