"""SQLAlchemy repository implementations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import desc, select, update

from fraud_detection.domain.entities import ModelMetadata, PredictionRecord
from fraud_detection.infrastructure.database import SessionFactory, session_scope
from fraud_detection.infrastructure.orm import LogEntryORM, ModelVersionORM, PredictionHistoryORM


class SQLAlchemyPredictionRepository:
    """Prediction history repository backed by SQLAlchemy."""

    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def save(self, record: PredictionRecord) -> None:
        """Persist a prediction record."""

        row = PredictionHistoryORM(
            request_id=record.request_id,
            model_version=record.model_version,
            payload=record.payload,
            prediction=record.prediction,
            probability=record.probability,
            explanations=record.explanations,
            created_at=record.created_at,
        )
        with session_scope(self._session_factory) as session:
            session.add(row)

    def list_recent(self, limit: int = 100) -> list[PredictionRecord]:
        """Return recent prediction records."""

        statement = (
            select(PredictionHistoryORM)
            .order_by(desc(PredictionHistoryORM.created_at))
            .limit(max(limit, 1))
        )
        with session_scope(self._session_factory) as session:
            rows = session.scalars(statement).all()
            return [
                PredictionRecord(
                    request_id=row.request_id,
                    model_version=row.model_version,
                    payload=row.payload,
                    prediction=row.prediction,
                    probability=row.probability,
                    explanations=row.explanations,
                    created_at=row.created_at,
                )
                for row in rows
            ]


class SQLAlchemyModelVersionRepository:
    """Model version repository backed by SQLAlchemy."""

    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def save(self, metadata: ModelMetadata) -> None:
        """Persist model metadata and mark it active if requested."""

        with session_scope(self._session_factory) as session:
            if metadata.is_active:
                session.execute(update(ModelVersionORM).values(is_active=False))
            row = ModelVersionORM(
                version=metadata.version,
                model_name=metadata.model_name,
                artifact_path=metadata.artifact_path,
                metrics=metadata.metrics,
                feature_names=metadata.feature_names,
                target_column=metadata.target_column,
                is_active=metadata.is_active,
                created_at=metadata.created_at,
            )
            session.merge(row)

    def latest(self) -> ModelMetadata | None:
        """Return the latest active model metadata."""

        statement = (
            select(ModelVersionORM)
            .where(ModelVersionORM.is_active.is_(True))
            .order_by(desc(ModelVersionORM.created_at))
            .limit(1)
        )
        with session_scope(self._session_factory) as session:
            row = session.scalars(statement).first()
            return _model_metadata_from_row(row) if row is not None else None

    def list_all(self) -> list[ModelMetadata]:
        """Return all model versions, newest first."""

        statement = select(ModelVersionORM).order_by(desc(ModelVersionORM.created_at))
        with session_scope(self._session_factory) as session:
            rows = session.scalars(statement).all()
            return [_model_metadata_from_row(row) for row in rows]


class SQLAlchemyLogRepository:
    """Repository for structured application log entries."""

    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def save(self, level: str, logger: str, message: str, context: dict[str, Any] | None = None) -> None:
        """Persist an operational log entry."""

        row = LogEntryORM(
            level=level.upper(),
            logger=logger,
            message=message,
            context=context or {},
        )
        with session_scope(self._session_factory) as session:
            session.add(row)


def _model_metadata_from_row(row: ModelVersionORM) -> ModelMetadata:
    """Convert a model version ORM row into a domain entity."""

    created_at = row.created_at if isinstance(row.created_at, datetime) else datetime.fromisoformat(row.created_at)
    return ModelMetadata(
        version=row.version,
        model_name=row.model_name,
        artifact_path=row.artifact_path,
        metrics=row.metrics,
        feature_names=row.feature_names,
        target_column=row.target_column,
        created_at=created_at,
        is_active=row.is_active,
    )
