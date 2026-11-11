"""
Application Settings & Configuration.

Uses pydantic-settings to manage environment variables, API prefixes,
and platform metadata in a structured, type-safe manner.
"""

from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    DrugAffinity platform application configuration.
    """

    app_name: str = "DrugAffinity API"
    app_version: str = "1.0.0"
    app_description: str = (
        "AI-Assisted Drug Discovery & Compound Matching Platform. "
        "Provides REST endpoints for target selection, dataset management, "
        "cheminformatics, molecular fingerprinting, and bioactivity prediction."
    )
    api_prefix: str = "/api"
    debug: bool = False
    cors_origins: List[str] = ["*"]

    # Reads optional .env file if present
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Application-wide settings instance
settings = Settings()
