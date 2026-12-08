from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
LOGGER = logging.getLogger(__name__)
_PRO_MODEL = re.compile(r"gemini-\d+(?:\.\d+)?-pro(?:-[a-z0-9]+)*")
_DISABLED = {"", "off", "false", "none", "0", "no"}


def _gemini_pro_model() -> str:
    configured = os.getenv("GEMINI_PRO_MODEL", DEFAULT_GEMINI_PRO_MODEL).strip()
    if not _PRO_MODEL.fullmatch(configured) or "flash" in configured:
        LOGGER.warning("GEMINI_PRO_MODEL must name a Gemini Pro model. Using %s.", DEFAULT_GEMINI_PRO_MODEL)
        configured = DEFAULT_GEMINI_PRO_MODEL
    for key in (
        "GEMINI_DEFAULT_MODEL", "GEMINI_COMPLEX_MODEL",
        "MULTIFORMAT_PLANNER_MODEL", "MULTIFORMAT_INVESTIGATION_MODEL",
    ):
        value = os.getenv(key, "").strip()
        if value.lower() not in _DISABLED and value != configured:
            LOGGER.warning("Ignoring model selection in %s. Live requests use %s.", key, configured)
    return configured


def _model_feature_enabled(key: str, legacy_key: str, *, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        value = os.getenv(legacy_key)
    return default if value is None else value.strip().lower() not in _DISABLED


def _load_repo_env(root: Path) -> None:
    env_path = root / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_records_path(root: Path) -> Path:
    configured = os.getenv("MULTIFORMAT_DUCKDB_PATH")
    default_path = root / "data" / "cricket_all.duckdb"
    if not configured:
        return default_path

    configured_path = Path(configured)
    if configured_path.exists():
        return configured_path

    normalized = configured.replace("\\", "/")
    if normalized.startswith("/app/"):
        remapped = root / normalized.removeprefix("/app/")
        if remapped.exists():
            return remapped

    return configured_path


@dataclass(frozen=True, slots=True)
class AppConfig:
    app_env: str
    duckdb_path: Path
    gemini_api_key: str | None
    gemini_pro_model: str
    multiformat_planner_enabled: bool
    multiformat_investigation_enabled: bool
    use_semantic_analytics_v2: bool
    semantic_v2_dev_fallback: bool

    @classmethod
    def from_env(cls) -> "AppConfig":
        root = Path(__file__).resolve().parents[2]
        _load_repo_env(root)
        app_env = os.getenv("APP_ENV", "development")
        fallback_env = os.getenv("SEMANTIC_V2_DEV_FALLBACK")
        semantic_v2_dev_fallback = (
            fallback_env.lower() in {"1", "true", "yes", "on"}
            if fallback_env is not None
            else app_env.lower() != "production"
        )
        return cls(
            app_env=app_env,
            duckdb_path=resolve_records_path(root),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_pro_model=_gemini_pro_model(),
            multiformat_planner_enabled=_model_feature_enabled(
                "MULTIFORMAT_PLANNER_ENABLED", "MULTIFORMAT_PLANNER_MODEL", default=False
            ),
            multiformat_investigation_enabled=_model_feature_enabled(
                "MULTIFORMAT_INVESTIGATION_ENABLED", "MULTIFORMAT_INVESTIGATION_MODEL", default=True
            ),
            use_semantic_analytics_v2=os.getenv("USE_SEMANTIC_ANALYTICS_V2", "true").lower() in {"1", "true", "yes", "on"},
            semantic_v2_dev_fallback=semantic_v2_dev_fallback,
        )
