"""Install the approved shared snapshot at Vercel build time."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, install_opener

import duckdb
from huggingface_hub import snapshot_download

from scripts.bootstrap_multiformat import check_multiformat_database, ensure_multiformat_database

ROOT = Path(__file__).resolve().parents[1]


class HttpsRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("The snapshot host redirected outside HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class PrivateBlobAccess(HttpsRedirects):
    def __init__(self, snapshot_url: str, token: str) -> None:
        super().__init__()
        self.snapshot_url = snapshot_url
        self.token = token

    def https_request(self, request):
        if request.full_url == self.snapshot_url:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return request


def remove_source_commentary(database: Path) -> None:
    """Keep the calculations and omit source text from the public app's package."""
    app_records = database.with_name("production-records.duckdb")
    source_path = str(database).replace("'", "''")
    target_path = str(app_records).replace("'", "''")
    with duckdb.connect(config={"threads": 2}) as connection:
        connection.execute(f"ATTACH '{source_path}' AS archive")
        connection.execute("ALTER TABLE archive.analytics.deliveries DROP COLUMN IF EXISTS commentary")
        connection.execute(f"ATTACH '{target_path}' AS app_records")
        connection.execute("COPY FROM DATABASE archive TO app_records")
    check_multiformat_database(app_records)
    app_records.replace(database)


def main() -> None:
    environment = os.getenv("VERCEL_ENV")
    if environment not in {"preview", "production"}:
        raise SystemExit("The cricket records build requires Vercel Preview or Production.")

    prefix = "CRICATLAS_PREVIEW_RECORDS" if environment == "preview" else "CRICATLAS_RECORDS"
    url = os.getenv(f"{prefix}_URL", "")
    checksum = os.getenv(f"{prefix}_SHA256", "")
    size = os.getenv(f"{prefix}_BYTES", "")
    location = urlsplit(url)
    if (
        location.scheme != "https"
        or not location.hostname
        or not re.fullmatch(r"[a-fA-F0-9]{64}", checksum)
        or not size.isdecimal()
        or int(size) <= 0
    ):
        raise SystemExit("Configure the approved snapshot's HTTPS URL, gzip SHA-256 and unpacked size.")

    private_blob = location.hostname.endswith(".private.blob.vercel-storage.com") and not location.query
    if environment == "production" and not private_blob:
        raise SystemExit("Use the connected private Blob store for the Production cricket records.")

    database = ROOT / "data" / "cricket_all.duckdb"
    if database.exists():
        raise SystemExit("Start the Vercel build with a clean data directory.")
    access = HttpsRedirects()
    if private_blob:
        token = os.getenv("BLOB_READ_WRITE_TOKEN")
        if os.getenv("BLOB_STORE_ID"):
            token = os.getenv("VERCEL_OIDC_TOKEN") or token
        if not token:
            raise SystemExit("Connect the private Blob store to this Vercel environment.")
        access = PrivateBlobAccess(url, token)
    install_opener(build_opener(access))
    try:
        with TemporaryDirectory() as work:
            manifest = Path(work) / "records.json"
            manifest.write_text(json.dumps({
                "url": url,
                "sha256": checksum.lower(),
                "database_bytes": int(size),
            }))
            ensure_multiformat_database(database, manifest)
            if environment == "production":
                remove_source_commentary(database)
    except Exception:
        raise SystemExit("Could not verify the approved cricket snapshot. Check storage access and the checksum.") from None

    snapshot_download(
        "Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
        local_dir=ROOT / "models" / "whisper-base",
        token=False,
    )


if __name__ == "__main__":
    main()
