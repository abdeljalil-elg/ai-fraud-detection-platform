"""Custom exception hierarchy for the fraud detection platform."""

from __future__ import annotations


class FraudDetectionError(Exception):
    """Base class for expected application errors."""


class ConfigurationError(FraudDetectionError):
    """Raised when application configuration is invalid or unavailable."""


class DataValidationError(FraudDetectionError):
    """Raised when input data violates a required contract."""


class ModelNotFoundError(FraudDetectionError):
    """Raised when a requested model artifact cannot be found."""


class PredictionError(FraudDetectionError):
    """Raised when an inference request cannot be completed."""


class AuthenticationError(FraudDetectionError):
    """Raised when credentials or tokens fail validation."""
