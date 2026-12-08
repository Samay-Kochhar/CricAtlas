"""Install the approved shared snapshot in a protected Vercel preview build."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, install_opener

from scripts.bootstrap_multiformat import ensure_multiformat_database

ROOT = Path(__file__).resolve().parents[1]


class HttpsRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("The snapshot host redirected outside HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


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
    install_opener(build_opener(HttpsRedirects()))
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


if __name__ == "__main__":
    main()
