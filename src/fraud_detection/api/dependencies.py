"""Dependency providers for FastAPI routes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import text

from fraud_detection.application.services import ModelInfoService, PredictionService
from fraud_detection.common.exceptions import AuthenticationError
from fraud_detection.config.loader import load_settings
from fraud_detection.config.settings import AppSettings
from fraud_detection.infrastructure.database import (
    SessionFactory,
    create_database_engine,
    create_session_factory,
    init_database,
)
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.infrastructure.repositories import (
    SQLAlchemyModelVersionRepository,
    SQLAlchemyPredictionRepository,
)
from fraud_detection.infrastructure.security import JWTTokenService, PasswordVerifier
from fraud_detection.ml.explainability import ModelExplainer
from fraud_detection.ml.inference import FraudPredictor

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings."""

    config_path = Path(os.getenv("FRAUD_CONFIG", "config/config.yaml"))
    return load_settings(config_path)


@lru_cache(maxsize=1)
def get_session_factory() -> SessionFactory:
    """Return a cached SQLAlchemy session factory."""

    settings = get_settings()
    engine = create_database_engine(settings.database)
    init_database(engine)
    return create_session_factory(engine)


@lru_cache(maxsize=1)
def get_registry() -> JoblibModelRegistry:
    """Return a cached filesystem model registry."""

    return JoblibModelRegistry(Path(get_settings().ml.model_dir))


@lru_cache(maxsize=1)
def get_predictor() -> FraudPredictor:
    """Return a cached predictor loaded from the latest model artifact."""

    return FraudPredictor(registry=get_registry(), explainer=ModelExplainer())


def get_prediction_repository() -> SQLAlchemyPredictionRepository:
    """Return a prediction repository instance."""

    return SQLAlchemyPredictionRepository(get_session_factory())


def get_model_version_repository() -> SQLAlchemyModelVersionRepository:
    """Return a model version repository instance."""

    return SQLAlchemyModelVersionRepository(get_session_factory())


def get_prediction_service() -> PredictionService:
    """Return the prediction application service."""

    return PredictionService(predictor=get_predictor(), repository=get_prediction_repository())


def get_model_info_service() -> ModelInfoService:
    """Return the model metadata application service."""

    return ModelInfoService(registry=get_registry(), repository=get_model_version_repository())


@lru_cache(maxsize=1)
def get_token_service() -> JWTTokenService:
    """Return a cached JWT token service."""

    return JWTTokenService(get_settings().api)


@lru_cache(maxsize=1)
def get_password_verifier() -> PasswordVerifier:
    """Return a cached password verifier."""

    api_settings = get_settings().api
    return PasswordVerifier(username=api_settings.username, password=api_settings.password)


def get_current_subject(token: str = Depends(oauth2_scheme)) -> str:
    """Validate a bearer token and return its subject."""

    try:
        return get_token_service().decode_access_token(token)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def check_database() -> str:
    """Return database connectivity status."""

    session_factory = get_session_factory()
    session = session_factory()
    try:
        session.execute(text("SELECT 1"))
        return "ok"
    finally:
        session.close()
