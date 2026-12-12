from urllib.request import Request

import duckdb
import pytest

from scripts import prepare_vercel_records


def test_production_requires_a_private_blob(monkeypatch):
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("CRICATLAS_RECORDS_URL", "https://example.test/records.gz")
    monkeypatch.setenv("CRICATLAS_RECORDS_SHA256", "a" * 64)
    monkeypatch.setenv("CRICATLAS_RECORDS_BYTES", "8000")

    with pytest.raises(SystemExit, match="connected private Blob store"):
        prepare_vercel_records.main()


def test_blob_credential_goes_only_to_the_configured_archive():
    url = "https://example.private.blob.vercel-storage.com/records.gz"
    access = prepare_vercel_records.PrivateBlobAccess(url, "test-credential")
    archive = access.https_request(Request(url))
    other_file = access.https_request(Request(url.replace("records.gz", "other.gz")))

    assert archive.get_header("Authorization") == "Bearer test-credential"
    assert "Authorization" not in archive.headers
    assert other_file.get_header("Authorization") is None


def test_production_records_omit_commentary_and_keep_views(tmp_path):
    database = tmp_path / "cricket_all.duckdb"
    with duckdb.connect(str(database)) as conn:
        conn.execute("CREATE SCHEMA analytics")
        conn.execute("CREATE TABLE analytics.coverage_summary AS SELECT 'ODI' AS format")
        conn.execute(
            "CREATE TABLE analytics.deliveries AS "
            "SELECT 'fixture' AS match_id, 'source text' AS commentary, 4 AS runs_total"
        )
        conn.execute("CREATE VIEW analytics.deliveries_v1 AS SELECT match_id AS p_match FROM analytics.deliveries")
        conn.execute("CREATE VIEW analytics.deliveries_odi AS SELECT * FROM analytics.deliveries")
        conn.execute("CREATE TABLE analytics.player_lookup AS SELECT 'Batter' AS player_name")

    prepare_vercel_records.remove_source_commentary(database)

    with duckdb.connect(str(database), read_only=True) as conn:
        assert conn.execute("SELECT * FROM analytics.deliveries_odi").fetchall() == [("fixture", 4)]
        assert conn.execute("SELECT * FROM analytics.deliveries_v1").fetchall() == [("fixture",)]
