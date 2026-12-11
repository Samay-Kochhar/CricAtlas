"""Install the approved shared snapshot in a protected Vercel preview build."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, install_opener

from huggingface_hub import snapshot_download

from scripts.bootstrap_multiformat import ensure_multiformat_database

ROOT = Path(__file__).resolve().parents[1]


class HttpsRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("The snapshot host redirected outside HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class PreviewBlobAccess(HttpsRedirects):
    def __init__(self, snapshot_url: str, token: str) -> None:
        super().__init__()
        self.snapshot_url = snapshot_url
        self.token = token

    def https_request(self, request):
        if request.full_url == self.snapshot_url:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return request


def main() -> None:
    if os.getenv("VERCEL_ENV") != "preview":
        raise SystemExit("Install preview cricket records only in the Vercel Preview environment.")

    url = os.getenv("CRICATLAS_PREVIEW_RECORDS_URL", "")
    checksum = os.getenv("CRICATLAS_PREVIEW_RECORDS_SHA256", "")
    size = os.getenv("CRICATLAS_PREVIEW_RECORDS_BYTES", "")
    if (
        urlsplit(url).scheme != "https"
        or not urlsplit(url).hostname
        or not re.fullmatch(r"[a-fA-F0-9]{64}", checksum)
        or not size.isdecimal()
        or int(size) <= 0
    ):
        raise SystemExit("Configure the approved snapshot's HTTPS URL, gzip SHA-256 and unpacked size for Preview.")

    database = ROOT / "data" / "cricket_all.duckdb"
    if database.exists():
        raise SystemExit("Start the preview build with a clean data directory.")
    access = HttpsRedirects()
    if (urlsplit(url).hostname or "").endswith(".private.blob.vercel-storage.com") and not urlsplit(url).query:
        token = os.getenv("BLOB_READ_WRITE_TOKEN")
        if os.getenv("BLOB_STORE_ID"):
            token = os.getenv("VERCEL_OIDC_TOKEN") or token
        if not token:
            raise SystemExit("Connect the private Blob store to this Preview build.")
        access = PreviewBlobAccess(url, token)
    install_opener(build_opener(access))
    try:
        with TemporaryDirectory() as work:
            manifest = Path(work) / "preview-records.json"
            manifest.write_text(json.dumps({
                "url": url,
                "sha256": checksum.lower(),
                "database_bytes": int(size),
            }))
            ensure_multiformat_database(database, manifest)
    except Exception:
        raise SystemExit("Could not verify the approved cricket snapshot. Check preview storage access and the checksum.") from None

    snapshot_download(
        "Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
        local_dir=ROOT / "models" / "whisper-base",
        token=False,
    )


if __name__ == "__main__":
    main()
