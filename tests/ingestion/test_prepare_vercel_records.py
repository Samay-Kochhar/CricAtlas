from urllib.request import Request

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
