"""Tests for model factory definitions."""

from __future__ import annotations

from fraud_detection.ml.models import get_model_specs


def test_model_specs_include_required_estimators() -> None:
    """Core model specs should always be available."""

    names = {spec.name for spec in get_model_specs(random_state=42)}

    assert {"logistic_regression", "random_forest", "gradient_boosting", "extra_trees"}.issubset(names)
