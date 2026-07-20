"""Centralized configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_application_credentials: str | None
    min_confidence_percent: float
    max_candidates: int
    app_host: str
    app_port: int


def get_settings() -> Settings:
    return Settings(
        google_application_credentials=os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
        min_confidence_percent=float(os.getenv("MIN_CONFIDENCE_PERCENT", "75")),
        max_candidates=int(os.getenv("MAX_CANDIDATES", "25")),
        app_host=os.getenv("APP_HOST", "127.0.0.1"),
        app_port=int(os.getenv("APP_PORT", "8000")),
    )
