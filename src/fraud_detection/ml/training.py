"""End-to-end model training orchestration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from fraud_detection.common.logging import get_logger, setup_logging
from fraud_detection.common.utils import utc_now, write_json
from fraud_detection.config.loader import load_settings
from fraud_detection.config.settings import AppSettings
from fraud_detection.domain.entities import ModelMetadata
from fraud_detection.domain.ports import ExperimentTracker, ModelVersionRepository
from fraud_detection.infrastructure.database import (
    create_database_engine,
    create_session_factory,
    init_database,
)
from fraud_detection.infrastructure.mlflow_tracker import MLflowExperimentTracker
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.infrastructure.repositories import SQLAlchemyModelVersionRepository
from fraud_detection.ml.cleaning import DataCleaner
from fraud_detection.ml.cross_validation import build_stratified_cv
from fraud_detection.ml.data import DataIngestionPipeline
from fraud_detection.ml.evaluation import evaluate_classifier
from fraud_detection.ml.explainability import ModelExplainer
from fraud_detection.ml.features import TransactionFeatureEngineer
from fraud_detection.ml.models import ModelSpec, get_model_specs
from fraud_detection.ml.preprocessing import build_preprocessor
from fraud_detection.ml.tuning import OptunaTuner
from fraud_detection.ml.validation import DataValidator

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ModelTrainingSummary:
    """Metrics and parameters for one trained model candidate."""

    model_name: str
    params: dict[str, Any]
    metrics: dict[str, float]
    confusion_matrix: list[list[int]]


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Result of a full training run."""

    best_model_name: str
    best_model_version: str
    best_metrics: dict[str, float]
    comparison: list[ModelTrainingSummary]


class FraudModelTrainer:
    """Train, compare, track, and register fraud detection models."""

    def __init__(
        self,
        settings: AppSettings,
        registry: JoblibModelRegistry,
        model_repository: ModelVersionRepository | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._model_repository = model_repository
        self._tracker = tracker
        self._ingestion = DataIngestionPipeline()
        self._cleaner = DataCleaner()
        self._validator = DataValidator(
            target_column=settings.ml.target_column,
            missing_threshold=settings.ml.missing_threshold,
        )
        self._explainer = ModelExplainer()

    def train(self, data_path: Path | str) -> TrainingResult:
        """Run training from raw data through model registration."""

        dataframe = self._cleaner.clean(self._ingestion.read(data_path))
        report = self._validator.validate_training_data(dataframe)
        for warning in report.warnings:
            logger.warning(warning)

        X, y = self._ingestion.split_features_target(dataframe, self._settings.ml.target_column)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self._settings.ml.test_size,
            stratify=y,
            random_state=self._settings.ml.random_state,
        )

        summaries: list[ModelTrainingSummary] = []
        best_pipeline: Pipeline | None = None
        best_summary: ModelTrainingSummary | None = None
        best_score = float("-inf")

        for spec in get_model_specs(random_state=self._settings.ml.random_state):
            try:
                summary, pipeline = self._train_candidate(spec, X_train, y_train, X_test, y_test)
            except Exception:
                logger.exception("Candidate model failed and will be skipped: %s", spec.name)
                continue
            summaries.append(summary)
            score = summary.metrics.get(self._settings.ml.scoring, summary.metrics["average_precision"])
            if score > best_score:
                best_score = score
                best_pipeline = pipeline
                best_summary = summary

        if best_pipeline is None or best_summary is None:
            raise RuntimeError("No model candidates were trained")

        feature_names = self._explainer.feature_names(best_pipeline)
        version = utc_now().strftime("%Y%m%d%H%M%S")
        metadata = ModelMetadata(
            version=version,
            model_name=best_summary.model_name,
            artifact_path="",
            metrics=best_summary.metrics,
            feature_names=feature_names,
            target_column=self._settings.ml.target_column,
        )
        persisted = self._registry.save(best_pipeline, metadata)
        if self._model_repository is not None:
            self._model_repository.save(persisted)

        self._write_model_comparison(summaries)
        return TrainingResult(
            best_model_name=best_summary.model_name,
            best_model_version=persisted.version,
            best_metrics=best_summary.metrics,
            comparison=summaries,
        )

    def _train_candidate(
        self,
        spec: ModelSpec,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> tuple[ModelTrainingSummary, Pipeline]:
        """Train and evaluate one model candidate."""

        logger.info("Training candidate model: %s", spec.name)
        params = spec.default_params
        cv_score: float | None = None
        if self._settings.ml.optimize_trials > 0:
            params, cv_score = OptunaTuner(self._settings.ml).tune(
                spec,
                X_train,
                y_train,
                build_pipeline=lambda classifier: self._build_pipeline(X_train, classifier),
            )

        classifier = spec.build(params)
        pipeline = self._build_pipeline(X_train, classifier)
        cv_scores = self._cross_validate(pipeline, X_train, y_train)
        pipeline.fit(X_train, y_train)
        evaluation = evaluate_classifier(pipeline, X_test, y_test)
        metrics = {
            **evaluation.metrics,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
        }
        if cv_score is not None:
            metrics["optuna_best_cv"] = cv_score
        summary = ModelTrainingSummary(
            model_name=spec.name,
            params=params,
            metrics=metrics,
            confusion_matrix=evaluation.confusion_matrix,
        )
        self._log_experiment(summary)
        return summary, pipeline

    def _build_pipeline(self, X: pd.DataFrame, classifier: BaseEstimator) -> Pipeline:
        """Build a complete sklearn pipeline for a classifier."""

        feature_engineer = TransactionFeatureEngineer(self._settings.ml.high_risk_countries)
        engineered = feature_engineer.fit_transform(X)
        preprocessor = build_preprocessor(engineered, self._settings.ml)
        return Pipeline(
            steps=[
                ("feature_engineering", feature_engineer),
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )

    def _cross_validate(self, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> Any:
        """Run stratified cross validation for a complete pipeline."""

        cv = build_stratified_cv(self._settings.ml, y)
        return cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=self._settings.ml.scoring,
            n_jobs=1,
        )

    def _log_experiment(self, summary: ModelTrainingSummary) -> None:
        """Log one model candidate to the configured experiment tracker."""

        if self._tracker is None:
            return
        self._tracker.log_run(
            model_name=summary.model_name,
            params=summary.params,
            metrics=summary.metrics,
        )

    def _write_model_comparison(self, summaries: list[ModelTrainingSummary]) -> None:
        """Write a JSON model comparison report for dashboard consumption."""

        output = {
            "models": [
                {
                    "model_name": summary.model_name,
                    "params": summary.params,
                    "metrics": summary.metrics,
                    "confusion_matrix": summary.confusion_matrix,
                }
                for summary in summaries
            ]
        }
        write_json(Path(self._settings.ml.model_dir) / "model_comparison.json", output)


def build_default_trainer(settings: AppSettings) -> FraudModelTrainer:
    """Create a production trainer with filesystem registry, SQLite metadata, and MLflow."""

    engine = create_database_engine(settings.database)
    init_database(engine)
    session_factory = create_session_factory(engine)
    return FraudModelTrainer(
        settings=settings,
        registry=JoblibModelRegistry(Path(settings.ml.model_dir)),
        model_repository=SQLAlchemyModelVersionRepository(session_factory),
        tracker=MLflowExperimentTracker(settings.mlflow),
    )


def main() -> None:
    """Train models from the command line."""

    parser = argparse.ArgumentParser(description="Train AI fraud detection models")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    settings = load_settings(args.config)
    setup_logging(Path("config/logging.yaml"), log_level=settings.log_level)
    result = build_default_trainer(settings).train(args.data)
    logger.info(
        "Training complete. Best model=%s version=%s metrics=%s",
        result.best_model_name,
        result.best_model_version,
        result.best_metrics,
    )
