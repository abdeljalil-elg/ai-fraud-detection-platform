"""SHAP integration and model explainability utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from fraud_detection.common.logging import get_logger

logger = get_logger(__name__)


class ModelExplainer:
    """Generate global and local explanations for fitted pipelines."""

    def feature_importance(self, pipeline: Pipeline, top_n: int = 25) -> pd.DataFrame:
        """Return global feature importance from coefficients or tree importances."""

        classifier = pipeline.named_steps.get("classifier")
        feature_names = self.feature_names(pipeline)
        values = _importance_values(classifier)
        if values is None:
            return pd.DataFrame(columns=["feature", "importance"])
        size = min(len(feature_names), len(values))
        frame = pd.DataFrame(
            {
                "feature": feature_names[:size],
                "importance": np.abs(values[:size]).astype(float),
            }
        )
        return frame.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    def explain_frame(self, pipeline: Pipeline, dataframe: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
        """Explain predictions using SHAP when possible, otherwise feature importance fallback."""

        try:
            transformed = pipeline[:-1].transform(dataframe)
            classifier = pipeline.named_steps["classifier"]
            feature_names = self.feature_names(pipeline)
            import shap

            explainer = shap.Explainer(classifier, transformed, feature_names=feature_names)
            shap_values = explainer(transformed)
            values = np.asarray(shap_values.values)
            if values.ndim == 3:
                values = values[:, :, 1]
            row_values = values[0]
            ranked = _rank_values(feature_names, row_values, top_n=top_n)
            return {"method": "shap", "top_features": ranked}
        except Exception as exc:
            logger.debug("SHAP explanation failed; falling back to feature importance: %s", exc)
            importance = self.feature_importance(pipeline, top_n=top_n)
            return {
                "method": "feature_importance_fallback",
                "top_features": importance.to_dict(orient="records"),
            }

    def feature_names(self, pipeline: Pipeline) -> list[str]:
        """Return transformed feature names from a fitted pipeline."""

        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            try:
                return [str(name) for name in preprocessor.get_feature_names_out()]
            except Exception:
                logger.debug("Could not extract preprocessor feature names", exc_info=True)
        return []


def _importance_values(classifier: Any) -> np.ndarray | None:
    """Extract importance values from a fitted classifier."""

    if classifier is None:
        return None
    if hasattr(classifier, "feature_importances_"):
        return np.asarray(classifier.feature_importances_, dtype=float)
    if hasattr(classifier, "coef_"):
        coefficients = np.asarray(classifier.coef_, dtype=float)
        return coefficients[0] if coefficients.ndim == 2 else coefficients
    return None


def _rank_values(feature_names: list[str], values: np.ndarray, top_n: int) -> list[dict[str, float | str]]:
    """Rank local explanation values by absolute magnitude."""

    size = min(len(feature_names), len(values))
    ranked = sorted(
        (
            {"feature": feature_names[index], "importance": float(abs(values[index])), "value": float(values[index])}
            for index in range(size)
        ),
        key=lambda item: float(item["importance"]),
        reverse=True,
    )
    return ranked[:top_n]
