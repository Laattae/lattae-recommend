from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    database_url: str = Field(
        default="postgresql+psycopg://lattae:lattae@localhost:5432/lattae",
        min_length=1,
        repr=False,
    )
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    default_limit: int = Field(default=20, ge=1, le=200)
    # Train the reco-ml-v3 ranker from DB logs at startup and register it for A/B serving.
    # Off by default so tests and local runs never touch a database; prod sets it true together
    # with a real DATABASE_URL (schema `app`).
    v3_training_enabled: bool = False
    # Feed catalog.json used when a request omits items. Empty -> requests must carry items.
    catalog_url: str = ""
    # Public metadata already filtered by API publication and playback policy.
    youtube_catalog_url: str = ""
    catalog_ttl_seconds: float = Field(default=60.0, gt=0, le=3600)
