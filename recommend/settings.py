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
