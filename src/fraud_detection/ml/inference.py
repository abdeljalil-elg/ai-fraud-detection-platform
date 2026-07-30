"""Prediction runtime for trained fraud models."""

from __future__ import annotations

import pandas as pd

from fraud_detection.common.exceptions import PredictionError
from fraud_detection.domain.entities import ModelMetadata, PredictionRequest, PredictionResult
from fraud_detection.domain.ports import ModelRegistry
from fraud_detection.ml.evaluation import predict_positive_probability
from fraud_detection.ml.explainability import ModelExplainer


class FraudPredictor:
    """Load the production model and execute online or batch predictions."""

    def __init__(self, registry: ModelRegistry, explainer: ModelExplainer | None = None) -> None:
        self._model, self._metadata = registry.load_latest()
        self._explainer = explainer or ModelExplainer()

    @property
    def model_version(self) -> str:
        """Return the loaded model version."""

        return self._metadata.version

    @property
    def model(self) -> object:
        """Return the loaded sklearn-compatible model pipeline."""

        return self._model

    @property
    def metadata(self) -> ModelMetadata:
        """Return metadata for the loaded model."""

        return self._metadata

    def predict(
        self,
        request: PredictionRequest,
        include_explanations: bool = True,
    ) -> PredictionResult:
        """Predict whether a single transaction is fraudulent."""

        try:
            dataframe = pd.DataFrame([request.features])
            probability = float(predict_positive_probability(self._model, dataframe)[0])
            prediction = int(probability >= 0.5)
            explanations = (
                self._explainer.explain_frame(self._model, dataframe)
                if include_explanations
                else {}
            )
            return PredictionResult(
                request_id=request.request_id,
                prediction=prediction,
                probability=probability,
                model_version=self._metadata.version,
                explanations=explanations,
            )
        except Exception as exc:
            raise PredictionError("Failed to generate fraud prediction") from exc

    def predict_batch(
        self,
        requests: list[PredictionRequest],
        include_explanations: bool = False,
    ) -> list[PredictionResult]:
        """Predict fraud risk for multiple transactions."""

        return [
            self.predict(request, include_explanations=include_explanations)
            for request in requests
        ]
