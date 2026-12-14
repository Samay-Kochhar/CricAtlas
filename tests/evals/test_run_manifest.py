import hashlib
import json

from scripts import run_manifest


def test_manifest_records_code_data_and_model_without_the_key(tmp_path, monkeypatch):
    records = tmp_path / "cricket_all.duckdb"
    records.write_bytes(b"cricket records")
    monkeypatch.setenv("MULTIFORMAT_DUCKDB_PATH", str(records))
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key")
    monkeypatch.setattr(run_manifest, "ODI_RECORDS", tmp_path / "missing.duckdb")

    manifest = run_manifest.build_manifest()

    assert len(manifest["code"]["commit"]) == 40
    assert isinstance(manifest["code"]["uncommitted_files"], int)
    assert manifest["data"]["published_release"].startswith("cricket-data-")
    assert manifest["data"]["all_formats_records"]["sha256"] == hashlib.sha256(b"cricket records").hexdigest()
    assert manifest["data"]["odi_records"] is None
    assert manifest["model"]["gemini_pro_model"].startswith("gemini-")
    assert manifest["model"]["gemini_key_set"] is True
    assert "secret-test-key" not in json.dumps(manifest)
