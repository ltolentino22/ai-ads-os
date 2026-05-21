"""Runtime configuration loaded from environment."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Mode(StrEnum):
    READ_ONLY = "read_only"
    SUGGEST = "suggest"
    AUTOPILOT = "autopilot"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")

    meta_access_token: str = Field(..., alias="META_ACCESS_TOKEN")
    meta_app_id: str | None = Field(default=None, alias="META_APP_ID")
    meta_app_secret: str | None = Field(default=None, alias="META_APP_SECRET")
    meta_ad_account_id: str = Field(..., alias="META_AD_ACCOUNT_ID")
    # For Launch Agent — set when you actually want to push paused ads to Meta
    meta_page_id: str | None = Field(default=None, alias="META_PAGE_ID")
    meta_instagram_actor_id: str | None = Field(
        default=None, alias="META_INSTAGRAM_ACTOR_ID"
    )

    db_path: Path = Field(default=Path("./data/ai_ads.db"), alias="AI_ADS_DB_PATH")
    mode: Mode = Field(default=Mode.READ_ONLY, alias="AI_ADS_MODE")
    default_model: str = Field(default="claude-opus-4-7", alias="AI_ADS_DEFAULT_MODEL")


def load_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
