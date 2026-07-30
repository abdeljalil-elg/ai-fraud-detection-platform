"""Model evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Evaluation metrics and confusion matrix for a classifier."""

    metrics: dict[str, float]
    confusion_matrix: list[list[int]]


def evaluate_classifier(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> EvaluationResult:
    """Evaluate a fitted binary classifier."""

    probabilities = predict_positive_probability(model, X_test)
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": _safe_metric(roc_auc_score, y_test, probabilities),
        "average_precision": _safe_metric(average_precision_score, y_test, probabilities),
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).astype(int).tolist()
    return EvaluationResult(metrics=metrics, confusion_matrix=matrix)


def predict_positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for classifiers with or without predict_proba."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return np.asarray(probabilities)[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    predictions = np.asarray(model.predict(X), dtype=float)
    return predictions


def _safe_metric(function: Any, y_true: pd.Series, y_score: np.ndarray) -> float:
    """Compute a metric and return NaN when it is undefined."""

    try:
        return float(function(y_true, y_score))
    except ValueError:
        return float("nan")
