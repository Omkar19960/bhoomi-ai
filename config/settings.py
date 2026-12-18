from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "BHOOMI AI"
    app_version: str = "0.1.0"
    debug: bool = False
    database_url: str = "sqlite:///./bhoomi_ai.db"
    api_base_url: str = "http://127.0.0.1:8000"
    model_dir: str = "models"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()