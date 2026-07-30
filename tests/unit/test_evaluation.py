"""Tests for model evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.ml.evaluation import evaluate_classifier, predict_positive_probability


class ProbabilisticClassifier:
    """Small classifier returning deterministic positive-class probabilities."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probabilities based on the row order."""

        probabilities = np.linspace(0.1, 0.9, len(X))
        return np.column_stack([1 - probabilities, probabilities])


def test_predict_positive_probability_uses_predict_proba() -> None:
    """Positive probabilities should be extracted from column index one."""

    dataframe = pd.DataFrame({"amount": [1, 2, 3]})

    probabilities = predict_positive_probability(ProbabilisticClassifier(), dataframe)

    assert probabilities.tolist() == [0.1, 0.5, 0.9]


def test_evaluate_classifier_returns_core_metrics() -> None:
    """Classifier evaluation should calculate all required metrics."""

    dataframe = pd.DataFrame({"amount": [1, 2, 3, 4]})
    target = pd.Series([0, 0, 1, 1])

    result = evaluate_classifier(ProbabilisticClassifier(), dataframe, target)

    assert result.metrics["accuracy"] == 1.0
    assert result.metrics["roc_auc"] == 1.0
    assert result.confusion_matrix == [[2, 0], [0, 2]]
