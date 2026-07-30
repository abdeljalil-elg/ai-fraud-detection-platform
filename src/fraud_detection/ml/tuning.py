"""Optuna hyperparameter tuning for sklearn pipelines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import optuna
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from fraud_detection.common.logging import get_logger
from fraud_detection.config.settings import MLSettings
from fraud_detection.ml.cross_validation import build_stratified_cv
from fraud_detection.ml.models import ModelSpec

logger = get_logger(__name__)


class OptunaTuner:
    """Tune model hyperparameters with cross-validated Optuna studies."""

    def __init__(self, settings: MLSettings) -> None:
        self._settings = settings

    def tune(
        self,
        spec: ModelSpec,
        X: pd.DataFrame,
        y: pd.Series,
        build_pipeline: Callable[[BaseEstimator], Pipeline],
    ) -> tuple[dict[str, Any], float]:
        """Tune one model spec and return best parameters with best score."""

        cv = build_stratified_cv(self._settings, y)

        def objective(trial: optuna.Trial) -> float:
            params = spec.suggest_params(trial)
            classifier = spec.build(params)
            pipeline = build_pipeline(classifier)
            scores = cross_val_score(
                pipeline,
                X,
                y,
                cv=cv,
                scoring=self._settings.scoring,
                n_jobs=1,
                error_score="raise",
            )
            return float(scores.mean())

        sampler = optuna.samplers.TPESampler(seed=self._settings.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler, study_name=spec.name)
        logger.info("Starting Optuna tuning for %s with %s trials", spec.name, self._settings.optimize_trials)
        study.optimize(objective, n_trials=self._settings.optimize_trials, show_progress_bar=False)
        logger.info("Finished tuning %s with best score %.4f", spec.name, study.best_value)
        return dict(study.best_params), float(study.best_value)
