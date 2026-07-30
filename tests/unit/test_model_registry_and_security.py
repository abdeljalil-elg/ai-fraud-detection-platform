"""Tests for artifact registry and security helpers."""

from __future__ import annotations

from pathlib import Path

from sklearn.dummy import DummyClassifier

from fraud_detection.config.settings import APISettings
from fraud_detection.domain.entities import ModelMetadata
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.infrastructure.security import JWTTokenService, PasswordVerifier


def test_joblib_model_registry_round_trips_model(tmp_path: Path) -> None:
    """A saved model should load with the same metadata."""

    registry = JoblibModelRegistry(tmp_path)
    model = DummyClassifier(strategy="most_frequent")
    metadata = ModelMetadata(
        version="v1",
        model_name="dummy",
        artifact_path="",
        metrics={"accuracy": 1.0},
        feature_names=["amount"],
        target_column="is_fraud",
    )

    saved = registry.save(model, metadata)
    loaded_model, loaded_metadata = registry.load_latest()

    assert saved.artifact_path.endswith("model.joblib")
    assert loaded_model.strategy == "most_frequent"
    assert loaded_metadata.version == "v1"


def test_password_verifier_and_jwt_token_service() -> None:
    """Credentials and JWT tokens should validate successfully."""

    api_settings = APISettings(jwt_secret_key="unit-test", username="admin", password="secret")
    verifier = PasswordVerifier(api_settings.username, api_settings.password)
    token_service = JWTTokenService(api_settings)

    assert verifier.verify("admin", "secret") is True
    assert verifier.verify("admin", "wrong") is False
    token = token_service.create_access_token("admin")
    assert token_service.decode_access_token(token) == "admin"
