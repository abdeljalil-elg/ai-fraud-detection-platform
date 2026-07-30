"""Streamlit dashboard for the AI Fraud Detection Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from fraud_detection.config.loader import load_settings
from fraud_detection.config.settings import AppSettings
from fraud_detection.domain.entities import PredictionRequest
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.ml.explainability import ModelExplainer
from fraud_detection.ml.inference import FraudPredictor

from fraud_detection.dashboard.components import (
    confusion_matrix_chart,
    feature_importance_chart,
    load_model_comparison,
    model_comparison_chart,
    precision_recall_chart,
    prediction_distribution,
    roc_curve_chart,
    score_dataframe,
)


@st.cache_resource(show_spinner=False)
def _settings() -> AppSettings:
    """Load dashboard settings once per Streamlit session."""

    return load_settings(Path("config/config.yaml"))


@st.cache_resource(show_spinner=False)
def _predictor(model_dir: str) -> FraudPredictor:
    """Load the production predictor once per Streamlit session."""

    return FraudPredictor(JoblibModelRegistry(Path(model_dir)), explainer=ModelExplainer())


def run() -> None:
    """Run the Streamlit dashboard."""

    st.set_page_config(
        page_title="AI Fraud Detection Platform",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    settings = _settings()
    st.title("AI Fraud Detection Platform")

    with st.sidebar:
        st.header("Model")
        st.caption(f"Environment: {settings.environment}")
        st.caption(f"Model directory: {settings.ml.model_dir}")
        st.divider()
        st.header("Navigation")
        section = st.radio(
            "Select view",
            ["Online Prediction", "Batch Scoring", "Model Analytics"],
            label_visibility="collapsed",
        )

    try:
        predictor = _predictor(str(settings.ml.model_dir))
    except Exception as exc:
        st.error(f"No production model is available yet: {exc}")
        st.info("Train a model with `python scripts/train.py --data data/raw/transactions.csv`.")
        return

    if section == "Online Prediction":
        _render_online_prediction(predictor)
    elif section == "Batch Scoring":
        _render_batch_scoring(predictor, settings)
    else:
        _render_model_analytics(predictor, settings)


def _render_online_prediction(predictor: FraudPredictor) -> None:
    """Render online prediction controls."""

    st.subheader("Online Prediction")
    sample = {
        "amount": 129.9,
        "hour": 2,
        "day_of_week": 5,
        "country": "US",
        "merchant_category": "electronics",
        "device_type": "mobile",
    }
    raw_payload = st.text_area("Transaction JSON", value=json.dumps(sample, indent=2), height=220)
    include_explanations = st.toggle("Include explanation", value=True)
    if st.button("Score Transaction", type="primary"):
        payload = _parse_json(raw_payload)
        if payload is None:
            return
        result = predictor.predict(
            PredictionRequest(features=payload),
            include_explanations=include_explanations,
        )
        columns = st.columns(3)
        columns[0].metric("Fraud Prediction", "Fraud" if result.prediction else "Legitimate")
        columns[1].metric("Fraud Probability", f"{result.probability:.2%}")
        columns[2].metric("Model Version", result.model_version)
        if result.explanations:
            st.json(result.explanations)


def _render_batch_scoring(predictor: FraudPredictor, settings: AppSettings) -> None:
    """Render CSV upload and batch scoring workflow."""

    st.subheader("Batch Scoring")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return

    dataframe = pd.read_csv(uploaded)
    scored = score_dataframe(predictor.model, dataframe, target_column=settings.ml.target_column)
    st.dataframe(scored, use_container_width=True)
    st.download_button(
        "Download Predictions",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )

    probabilities = scored["fraud_probability"]
    st.plotly_chart(prediction_distribution(probabilities), use_container_width=True)

    if settings.ml.target_column in dataframe.columns:
        y_true = dataframe[settings.ml.target_column].astype(int)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(roc_curve_chart(y_true, probabilities), use_container_width=True)
            st.plotly_chart(confusion_matrix_chart(y_true, probabilities), use_container_width=True)
        with right:
            st.plotly_chart(precision_recall_chart(y_true, probabilities), use_container_width=True)


def _render_model_analytics(predictor: FraudPredictor, settings: AppSettings) -> None:
    """Render model comparison and global explanation views."""

    st.subheader("Model Analytics")
    metadata = predictor.metadata
    columns = st.columns(4)
    columns[0].metric("Model", metadata.model_name)
    columns[1].metric("Version", metadata.version)
    columns[2].metric("ROC AUC", f"{metadata.metrics.get('roc_auc', float('nan')):.3f}")
    columns[3].metric("Average Precision", f"{metadata.metrics.get('average_precision', float('nan')):.3f}")

    st.plotly_chart(feature_importance_chart(predictor.model), use_container_width=True)

    comparison = load_model_comparison(settings)
    if not comparison.empty:
        st.plotly_chart(model_comparison_chart(comparison), use_container_width=True)
        st.dataframe(comparison, use_container_width=True)


def _parse_json(raw_payload: str) -> dict[str, Any] | None:
    """Parse a JSON object from a Streamlit text area."""

    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
        return None
    if not isinstance(payload, dict):
        st.error("Payload must be a JSON object.")
        return None
    return payload


if __name__ == "__main__":
    run()
