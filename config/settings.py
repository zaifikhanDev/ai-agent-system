"""
config/settings.py
──────────────────
Centralised configuration loaded from environment variables / .env file.
All modules import from here — never hard-code secrets elsewhere.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ───────────────────────────────────────────────────────────
    app_name: str = "AI Agent System"
    app_version: str = "1.0.0"
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = True

    # ── AI / LLM ──────────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o-mini"
    openai_max_tokens: int = 2048
    openai_temperature: float = 0.7

    # ── External API ──────────────────────────────────────────────────────────
    external_api_key: str = Field(default="", alias="EXTERNAL_API_KEY")
    external_api_base_url: str = "https://newsapi.org/v2"

    # ── Email ─────────────────────────────────────────────────────────────────
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""

    # ── Storage ───────────────────────────────────────────────────────────────
    base_dir: Path = Path(__file__).parent.parent
    leads_output_dir: Path = Path("data/leads")
    reports_output_dir: Path = Path("data/reports")

    # ── Scraping ──────────────────────────────────────────────────────────────
    max_scrape_pages: int = 5
    scrape_delay_seconds: float = 2.0

    # ── Memory ────────────────────────────────────────────────────────────────
    max_conversation_history: int = 20   # messages kept per session
    session_ttl_seconds: int = 3600      # 1 hour

    def ensure_dirs(self) -> None:
        """Create output directories if they don't exist."""
        for d in [self.leads_output_dir, self.reports_output_dir]:
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s