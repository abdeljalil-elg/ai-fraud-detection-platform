"""Prediction routes."""

from __future__ import annotations

from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, status

from fraud_detection.api.dependencies import get_current_subject, get_prediction_service
from fraud_detection.api.schemas import (
    BatchPredictionPayload,
    BatchPredictionResponse,
    PredictionPayload,
    PredictionResponse,
)
from fraud_detection.application.services import PredictionService
from fraud_detection.common.exceptions import DataValidationError, PredictionError
from fraud_detection.domain.entities import PredictionResult
from fraud_detection.monitoring.metrics import (
    PREDICTION_BATCH_SIZE,
    PREDICTION_LATENCY,
    record_prediction,
)

router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionPayload,
    service: PredictionService = Depends(get_prediction_service),
    _: str = Depends(get_current_subject),
) -> PredictionResponse:
    """Predict fraud for one transaction."""

    start = perf_counter()
    try:
        result = service.predict(
            features=payload.features,
            include_explanations=payload.include_explanations,
        )
        record_prediction(result.prediction, result.model_version)
        return _response_from_result(result)
    except DataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(perf_counter() - start)


@router.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionPayload,
    service: PredictionService = Depends(get_prediction_service),
    _: str = Depends(get_current_subject),
) -> BatchPredictionResponse:
    """Predict fraud for a batch of transactions."""

    start = perf_counter()
    PREDICTION_BATCH_SIZE.observe(len(payload.records))
    try:
        results = service.predict_batch(
            records=payload.records,
            include_explanations=payload.include_explanations,
        )
        for result in results:
            record_prediction(result.prediction, result.model_version)
        return BatchPredictionResponse(results=[_response_from_result(result) for result in results])
    except DataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(perf_counter() - start)


def _response_from_result(result: PredictionResult) -> PredictionResponse:
    """Convert a domain prediction result to an API response schema."""

    return PredictionResponse(
        request_id=result.request_id,
        prediction=result.prediction,
        probability=result.probability,
        model_version=result.model_version,
        explanations=result.explanations,
        created_at=result.created_at,
    )
