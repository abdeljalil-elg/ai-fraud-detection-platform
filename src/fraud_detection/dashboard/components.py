"""Reusable Streamlit dashboard components and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from fraud_detection.common.utils import read_json
from fraud_detection.config.settings import AppSettings
from fraud_detection.ml.evaluation import predict_positive_probability
from fraud_detection.ml.explainability import ModelExplainer


def load_model_comparison(settings: AppSettings) -> pd.DataFrame:
    """Load model comparison metrics from the latest training report."""

    comparison_path = Path(settings.ml.model_dir) / "model_comparison.json"
    if not comparison_path.exists():
        return pd.DataFrame()
    payload = read_json(comparison_path)
    rows: list[dict[str, Any]] = []
    for item in payload.get("models", []):
        metrics = item.get("metrics", {})
        rows.append({"model_name": item.get("model_name", "unknown"), **metrics})
    return pd.DataFrame(rows)


def prediction_distribution(probabilities: pd.Series) -> go.Figure:
    """Render a histogram of fraud probabilities."""

    figure = px.histogram(
        probabilities,
        nbins=30,
        labels={"value": "Fraud probability"},
        title="Prediction Distribution",
    )
    figure.update_layout(showlegend=False, bargap=0.05)
    return figure


def model_comparison_chart(comparison: pd.DataFrame) -> go.Figure:
    """Render a model comparison bar chart."""

    metric_columns = [column for column in ["average_precision", "roc_auc", "f1", "recall"] if column in comparison]
    if not metric_columns:
        return go.Figure()
    melted = comparison.melt(id_vars="model_name", value_vars=metric_columns, var_name="metric")
    return px.bar(
        melted,
        x="model_name",
        y="value",
        color="metric",
        barmode="group",
        title="Model Comparison",
    )


def roc_curve_chart(y_true: pd.Series, probabilities: pd.Series) -> go.Figure:
    """Render a ROC curve."""

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model"))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line={"dash": "dash"}))
    figure.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return figure


def precision_recall_chart(y_true: pd.Series, probabilities: pd.Series) -> go.Figure:
    """Render a precision-recall curve."""

    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="Model"))
    figure.update_layout(title="Precision Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
    return figure


def confusion_matrix_chart(y_true: pd.Series, probabilities: pd.Series) -> go.Figure:
    """Render a confusion matrix heatmap at threshold 0.5."""

    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return px.imshow(
        matrix,
        text_auto=True,
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        title="Confusion Matrix",
    )


def feature_importance_chart(model: Any, top_n: int = 20) -> go.Figure:
    """Render global feature importance for the fitted model."""

    importance = ModelExplainer().feature_importance(model, top_n=top_n)
    if importance.empty:
        return go.Figure()
    return px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Feature Importance",
    )


def score_dataframe(model: Any, dataframe: pd.DataFrame, target_column: str | None = None) -> pd.DataFrame:
    """Add predictions and probabilities to an uploaded dataframe."""

    features = dataframe.drop(columns=[target_column]) if target_column and target_column in dataframe else dataframe
    probabilities = pd.Series(predict_positive_probability(model, features), name="fraud_probability")
    output = dataframe.copy()
    output["fraud_probability"] = probabilities
    output["fraud_prediction"] = (probabilities >= 0.5).astype(int)
    return output
