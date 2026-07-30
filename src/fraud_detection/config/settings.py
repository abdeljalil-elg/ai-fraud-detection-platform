"""Typed application settings."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseModel):
    """Database connection settings."""

    url: str = "sqlite:///./fraud_detection.db"
    echo: bool = False


class APISettings(BaseModel):
    """FastAPI and authentication settings."""

    host: str = "0.0.0.0"
    port: int = 8000
    jwt_secret_key: str = "change-this-secret-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    username: str = "admin"
    password: str = "change-me"


class MLSettings(BaseModel):
    """Machine learning pipeline settings."""

    target_column: str = "is_fraud"
    model_dir: Path = Path("./models")
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    optimize_trials: int = 25
    scoring: str = "average_precision"
    missing_threshold: float = 0.4
    outlier_iqr_multiplier: float = 1.5
    high_risk_countries: list[str] = Field(default_factory=lambda: ["NG", "RU", "KP", "IR", "SY"])

    @field_validator("test_size")
    @classmethod
    def validate_test_size(cls, value: float) -> float:
        """Validate that the holdout split is a probability."""

        if not 0.0 < value < 1.0:
            msg = "test_size must be between 0 and 1"
            raise ValueError(msg)
        return value

    @field_validator("cv_folds", "optimize_trials")
    @classmethod
    def validate_positive_integer(cls, value: int) -> int:
        """Validate positive integer settings."""

        if value <= 0:
            msg = "integer setting must be positive"
            raise ValueError(msg)
        return value


class MLflowSettings(BaseModel):
    """MLflow experiment tracking settings."""

    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "ai-fraud-detection"
    enabled: bool = True


class AppSettings(BaseSettings):
    """Top-level application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        env_prefix="FRAUD_",
        extra="ignore",
    )

    app_name: str = "AI Fraud Detection Platform"
    environment: str = "local"
    log_level: str = "INFO"
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    api: APISettings = Field(default_factory=APISettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
