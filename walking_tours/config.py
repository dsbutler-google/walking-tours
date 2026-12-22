"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration is missing or invalid."""


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings sourced from environment variables (and optional .env file)."""

    gemini_api_key: str
    google_maps_api_key: str
    google_maps_browser_api_key: str
    google_maps_server_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    default_center_lat: float = 51.5074
    default_center_lng: float = -0.1278
    default_zoom: int = 14
    http_timeout_seconds: int = 15
    enable_wikipedia: bool = True
    port: int = 5000
    flask_debug: bool = False

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "AppConfig":
        """Build AppConfig from OS environment variables without overwriting shell values."""
        if load_dotenv_file:
            load_dotenv(override=False)

        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        maps_key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
        browser_key = os.environ.get("GOOGLE_MAPS_BROWSER_API_KEY", "").strip() or maps_key
        server_key = os.environ.get("GOOGLE_MAPS_SERVER_API_KEY", "").strip() or maps_key

        return cls(
            gemini_api_key=gemini_key,
            google_maps_api_key=maps_key,
            google_maps_browser_api_key=browser_key,
            google_maps_server_api_key=server_key,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
            or "gemini-2.5-flash",
            default_center_lat=_parse_float(os.environ.get("DEFAULT_MAP_LAT"), 51.5074),
            default_center_lng=_parse_float(os.environ.get("DEFAULT_MAP_LNG"), -0.1278),
            default_zoom=_parse_int(os.environ.get("DEFAULT_MAP_ZOOM"), 14),
            http_timeout_seconds=_parse_int(os.environ.get("HTTP_TIMEOUT_SECONDS"), 15),
            enable_wikipedia=_parse_bool(os.environ.get("ENABLE_WIKIPEDIA"), True),
            port=_parse_int(os.environ.get("PORT"), 5000),
            flask_debug=_parse_bool(os.environ.get("FLASK_DEBUG"), False),
        )

    def missing_required_keys(self) -> list[str]:
        """Return missing required API key environment variable names."""
        missing: list[str] = []
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if not (self.google_maps_browser_api_key and self.google_maps_server_api_key):
            missing.append("GOOGLE_MAPS_API_KEY")
        return missing

    def validate_required_keys(self) -> None:
        """Raise ConfigurationError if required API keys are missing."""
        missing = self.missing_required_keys()
        if missing:
            raise ConfigurationError(
                "Missing required API key environment variable(s): "
                + ", ".join(missing)
                + ". Set GEMINI_API_KEY and GOOGLE_MAPS_API_KEY (see .env.example)."
            )
