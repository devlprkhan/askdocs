from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    base_url: str = "https://openrouter.ai"
    api_key: str = ""
    model: str = "nvidia/nemotron-3.5-lightning:free"

    embed_base_url: str = "http://localhost:11434/v1"
    embed_model: str = "nomic-embed-text"

    db_path: str = "askdocs.db"
    api_keys: str = ""
    max_concurrency: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
