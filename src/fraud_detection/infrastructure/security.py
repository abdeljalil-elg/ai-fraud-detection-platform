"""JWT authentication utilities."""

from __future__ import annotations

import hashlib
import hmac
from datetime import timedelta
from typing import Any

import jwt

from fraud_detection.common.exceptions import AuthenticationError
from fraud_detection.common.utils import utc_now
from fraud_detection.config.settings import APISettings


class PasswordVerifier:
    """Verify configured credentials using constant-time comparison."""

    def __init__(self, username: str, password: str) -> None:
        self._username = username
        self._password_hash = _hash_secret(password)

    def verify(self, username: str, password: str) -> bool:
        """Return true when username and password match configured credentials."""

        username_matches = hmac.compare_digest(username, self._username)
        password_matches = hmac.compare_digest(_hash_secret(password), self._password_hash)
        return username_matches and password_matches


class JWTTokenService:
    """Create and validate JSON Web Tokens for API authentication."""

    def __init__(self, settings: APISettings) -> None:
        self._secret_key = settings.jwt_secret_key
        self._algorithm = settings.jwt_algorithm
        self._expires = timedelta(minutes=settings.access_token_expire_minutes)

    def create_access_token(self, subject: str) -> str:
        """Create a signed access token for a subject."""

        now = utc_now()
        payload: dict[str, Any] = {
            "sub": subject,
            "iat": int(now.timestamp()),
            "exp": int((now + self._expires).timestamp()),
        }
        return jwt.encode(payload, self._secret_key, algorithm=self._algorithm)

    def decode_access_token(self, token: str) -> str:
        """Validate a token and return its subject."""

        try:
            payload = jwt.decode(token, self._secret_key, algorithms=[self._algorithm])
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid or expired access token") from exc
        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject:
            raise AuthenticationError("Access token has no subject")
        return subject


def _hash_secret(value: str) -> str:
    """Hash a secret for constant-time comparison without storing plaintext internally."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()
