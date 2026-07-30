"""Tests for runtime inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.domain.entities import ModelMetadata, PredictionRequest
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.ml.inference import FraudPredictor


class ConstantFraudModel:
    """Serializable test model with sklearn-like predict_proba."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return a high fraud probability for every input row."""

        probabilities = np.full(shape=len(X), fill_value=0.87)
        return np.column_stack([1 - probabilities, probabilities])


def test_fraud_predictor_generates_prediction(tmp_path: Path) -> None:
    """FraudPredictor should load a registry model and return a prediction result."""

    registry = JoblibModelRegistry(tmp_path)
    metadata = ModelMetadata(
        version="v1",
        model_name="constant",
        artifact_path="",
        metrics={"roc_auc": 1.0},
        feature_names=["amount"],
        target_column="is_fraud",
    )
    registry.save(ConstantFraudModel(), metadata)

    predictor = FraudPredictor(registry)
    result = predictor.predict(PredictionRequest(features={"amount": 100.0}), include_explanations=False)

    assert result.prediction == 1
    assert result.probability == 0.87
    assert result.model_version == "v1"
