"""Authentication routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from fraud_detection.api.dependencies import get_password_verifier, get_token_service
from fraud_detection.api.schemas import LoginRequest, TokenResponse
from fraud_detection.infrastructure.security import JWTTokenService, PasswordVerifier

router = APIRouter(tags=["authentication"])


@router.post("/auth/token", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    verifier: PasswordVerifier = Depends(get_password_verifier),
    token_service: JWTTokenService = Depends(get_token_service),
) -> TokenResponse:
    """Authenticate a user and issue a JWT."""

    if not verifier.verify(payload.username, payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenResponse(access_token=token_service.create_access_token(payload.username))
