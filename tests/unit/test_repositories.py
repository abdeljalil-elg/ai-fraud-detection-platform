"""Tests for SQLAlchemy repositories."""

from __future__ import annotations

from fraud_detection.config.settings import AppSettings
from fraud_detection.domain.entities import ModelMetadata, PredictionRecord
from fraud_detection.infrastructure.database import (
    create_database_engine,
    create_session_factory,
    init_database,
)
from fraud_detection.infrastructure.repositories import (
    SQLAlchemyLogRepository,
    SQLAlchemyModelVersionRepository,
    SQLAlchemyPredictionRepository,
)


def test_sqlalchemy_repositories_persist_records(settings: AppSettings) -> None:
    """Repositories should persist predictions, models, and logs."""

    engine = create_database_engine(settings.database)
    init_database(engine)
    session_factory = create_session_factory(engine)
    predictions = SQLAlchemyPredictionRepository(session_factory)
    models = SQLAlchemyModelVersionRepository(session_factory)
    logs = SQLAlchemyLogRepository(session_factory)

    predictions.save(
        PredictionRecord(
            request_id="request-1",
            model_version="v1",
            payload={"amount": 10},
            prediction=0,
            probability=0.12,
            explanations={},
        )
    )
    models.save(
        ModelMetadata(
            version="v1",
            model_name="dummy",
            artifact_path="/tmp/model.joblib",
            metrics={"accuracy": 1.0},
            feature_names=["amount"],
            target_column="is_fraud",
        )
    )
    logs.save("INFO", "test", "message", {"unit": True})

    assert predictions.list_recent(limit=1)[0].request_id == "request-1"
    assert models.latest() is not None
    assert models.list_all()[0].version == "v1"
