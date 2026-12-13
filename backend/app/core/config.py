"""Application configuration loaded exclusively from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ComputeBackendMode = Literal["local_cpu", "colab_remote", "colab_api", "gpu_worker"]

_DISALLOWED_PLACEHOLDER_PREFIXES: tuple[str, ...] = (
    "change-me",
    "replace-me",
    "secret",
)


class Settings(BaseSettings):
    """FormSynth backend settings parsed from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Database
    database_url: str = Field(default="")
    migration_database_url: str = Field(default="")

    # Redis & Celery
    redis_url: str = Field(default="redis://localhost:6379/0")
    celery_broker_url: str = Field(default="redis://localhost:6379/0")
    celery_result_backend: str = Field(default="redis://localhost:6379/1")
    celery_task_always_eager: bool = Field(default=False)

    # Authentication & JWT (zero hardcoded secrets)
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = Field(default="HS256")
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1)
    jwt_refresh_token_expire_days: int = Field(default=7, ge=1)

    # File storage
    storage_dir: str = Field(default="./data/uploads")

    # Hybrid Compute Backend
    compute_backend: ComputeBackendMode = Field(default="local_cpu")
    colab_worker_url: str = Field(default="")
    colab_worker_token: str = Field(default="")
    colab_timeout_seconds: float = Field(default=180.0, gt=0.0)

    # CORS
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    @property
    def cors_origins_list(self) -> list[str]:
        """Return non-empty CORS origins split from comma-separated env var."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def require_jwt_secret_key(self) -> str:
        """Validate and return JWT_SECRET_KEY; raises RuntimeError if unset or insecure."""
        key = self.jwt_secret_key.strip()
        if len(key) < 16:
            raise RuntimeError(
                "JWT_SECRET_KEY environment variable must be set (at least 16 characters)."
            )
        lowered = key.lower()
        if any(lowered.startswith(prefix) for prefix in _DISALLOWED_PLACEHOLDER_PREFIXES):
            raise RuntimeError(
                "JWT_SECRET_KEY is still set to a placeholder value. "
                "Provide a unique secret via environment variable."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (call .cache_clear() in tests after changing env)."""
    return Settings()
