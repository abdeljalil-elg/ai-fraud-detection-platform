"""Filesystem model registry based on joblib artifacts."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from fraud_detection.common.constants import MODEL_ARTIFACT_NAME, MODEL_METADATA_NAME
from fraud_detection.common.exceptions import ModelNotFoundError
from fraud_detection.common.utils import ensure_directory, read_json, write_json
from fraud_detection.domain.entities import ModelMetadata


class JoblibModelRegistry:
    """Store and retrieve sklearn-compatible model artifacts on disk."""

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = ensure_directory(model_dir)

    def save(self, model: Any, metadata: ModelMetadata) -> ModelMetadata:
        """Persist a model and metadata, returning metadata with artifact path set."""

        version_dir = ensure_directory(self._model_dir / metadata.version)
        artifact_path = version_dir / MODEL_ARTIFACT_NAME
        joblib.dump(model, artifact_path)
        persisted = replace(metadata, artifact_path=str(artifact_path))
        write_json(version_dir / MODEL_METADATA_NAME, _metadata_to_dict(persisted))
        write_json(self._model_dir / "latest.json", {"version": persisted.version})
        return persisted

    def load_latest(self) -> tuple[Any, ModelMetadata]:
        """Load the latest model artifact and metadata."""

        metadata = self.latest_metadata()
        artifact_path = Path(metadata.artifact_path)
        if not artifact_path.exists():
            msg = f"Model artifact is missing: {artifact_path}"
            raise ModelNotFoundError(msg)
        return joblib.load(artifact_path), metadata

    def latest_metadata(self) -> ModelMetadata:
        """Return metadata for the latest registered model."""

        latest_path = self._model_dir / "latest.json"
        if not latest_path.exists():
            msg = f"No latest model metadata found in {self._model_dir}"
            raise ModelNotFoundError(msg)
        latest = read_json(latest_path)
        version = str(latest["version"])
        metadata_path = self._model_dir / version / MODEL_METADATA_NAME
        if not metadata_path.exists():
            msg = f"Model metadata is missing: {metadata_path}"
            raise ModelNotFoundError(msg)
        return _metadata_from_dict(read_json(metadata_path))


def _metadata_to_dict(metadata: ModelMetadata) -> dict[str, Any]:
    """Serialize model metadata for JSON storage."""

    return {
        "version": metadata.version,
        "model_name": metadata.model_name,
        "artifact_path": metadata.artifact_path,
        "metrics": metadata.metrics,
        "feature_names": metadata.feature_names,
        "target_column": metadata.target_column,
        "created_at": metadata.created_at.isoformat(),
        "is_active": metadata.is_active,
    }


def _metadata_from_dict(payload: dict[str, Any]) -> ModelMetadata:
    """Deserialize model metadata from JSON storage."""

    return ModelMetadata(
        version=str(payload["version"]),
        model_name=str(payload["model_name"]),
        artifact_path=str(payload["artifact_path"]),
        metrics={str(key): float(value) for key, value in payload.get("metrics", {}).items()},
        feature_names=[str(value) for value in payload.get("feature_names", [])],
        target_column=str(payload["target_column"]),
        created_at=datetime.fromisoformat(str(payload["created_at"])),
        is_active=bool(payload.get("is_active", True)),
    )
