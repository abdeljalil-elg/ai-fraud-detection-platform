"""MLflow experiment tracking adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fraud_detection.common.logging import get_logger
from fraud_detection.config.settings import MLflowSettings

logger = get_logger(__name__)


class MLflowExperimentTracker:
    """Log model training runs to MLflow when tracking is enabled."""

    def __init__(self, settings: MLflowSettings) -> None:
        self._settings = settings

    def log_run(
        self,
        model_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        artifacts: list[str] | None = None,
    ) -> None:
        """Record parameters, metrics, and artifacts in MLflow."""

        if not self._settings.enabled:
            logger.debug("MLflow disabled; skipping run logging for %s", model_name)
            return

        try:
            import mlflow
        except ImportError:
            logger.warning("MLflow is not installed; skipping experiment tracking")
            return

        mlflow.set_tracking_uri(self._settings.tracking_uri)
        mlflow.set_experiment(self._settings.experiment_name)
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(_flatten_params(params))
            mlflow.log_metrics(metrics)
            for artifact in artifacts or []:
                artifact_path = Path(artifact)
                if artifact_path.exists():
                    mlflow.log_artifact(str(artifact_path))


def _flatten_params(params: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Flatten nested parameter dictionaries for MLflow logging."""

    flattened: dict[str, str | int | float | bool] = {}
    for key, value in params.items():
        if isinstance(value, dict):
            for child_key, child_value in _flatten_params(value).items():
                flattened[f"{key}.{child_key}"] = child_value
        elif isinstance(value, str | int | float | bool):
            flattened[key] = value
        else:
            flattened[key] = str(value)
    return flattened
