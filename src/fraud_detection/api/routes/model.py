"""Model metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from fraud_detection.api.dependencies import get_current_subject, get_model_info_service
from fraud_detection.api.schemas import ModelInfoResponse, ModelVersionsResponse
from fraud_detection.application.services import ModelInfoService
from fraud_detection.common.exceptions import ModelNotFoundError
from fraud_detection.domain.entities import ModelMetadata

router = APIRouter(tags=["model"])


@router.get("/model_info", response_model=ModelInfoResponse)
def model_info(
    service: ModelInfoService = Depends(get_model_info_service),
    _: str = Depends(get_current_subject),
) -> ModelInfoResponse:
    """Return metadata for the active production model."""

    try:
        return _response_from_metadata(service.latest())
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/model_versions", response_model=ModelVersionsResponse)
def model_versions(
    service: ModelInfoService = Depends(get_model_info_service),
    _: str = Depends(get_current_subject),
) -> ModelVersionsResponse:
    """Return all registered model versions."""

    return ModelVersionsResponse(
        versions=[_response_from_metadata(metadata) for metadata in service.list_versions()]
    )


def _response_from_metadata(metadata: ModelMetadata) -> ModelInfoResponse:
    """Convert model metadata to an API response."""

    return ModelInfoResponse(
        version=metadata.version,
        model_name=metadata.model_name,
        artifact_path=metadata.artifact_path,
        metrics=metadata.metrics,
        feature_names=metadata.feature_names,
        target_column=metadata.target_column,
        created_at=metadata.created_at,
        is_active=metadata.is_active,
    )
