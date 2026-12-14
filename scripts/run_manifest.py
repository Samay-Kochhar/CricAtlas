"""Record which code, data and model produced an evaluation result.

Every evaluation report stores this "manifest", so two scores can be compared:
if a score changes, the manifests show whether the code, the records or the
model changed. The Gemini key is never recorded, only whether one was set.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_MANIFEST = ROOT / "data" / "multiformat-download.json"
ODI_RECORDS = ROOT / "data" / "odi_analytics.duckdb"


def _git(*args: str) -> str:
    result = subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def _file_version(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def build_manifest() -> dict[str, Any]:
    from backend.app.config import AppConfig

    config = AppConfig.from_env()
    release_url = json.loads(DOWNLOAD_MANIFEST.read_text(encoding="utf-8")).get("url", "")
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": {
            "commit": _git("rev-parse", "HEAD") or None,
            # Uncommitted changes mean the commit alone does not describe the code.
            "uncommitted_files": len([line for line in _git("status", "--porcelain").splitlines() if line]),
        },
        "data": {
            "published_release": release_url.rsplit("/", 2)[-2] if release_url.count("/") >= 2 else None,
            "all_formats_records": _file_version(Path(config.duckdb_path)),
            "odi_records": _file_version(ODI_RECORDS),
        },
        "model": {
            "gemini_pro_model": config.gemini_pro_model,
            "gemini_key_set": bool(config.gemini_api_key),
            "planner_enabled": config.multiformat_planner_enabled,
            "investigation_enabled": config.multiformat_investigation_enabled,
        },
    }
