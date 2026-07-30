"""Configuration package."""

from __future__ import annotations

from fraud_detection.config.loader import load_settings
from fraud_detection.config.settings import AppSettings

__all__ = ["AppSettings", "load_settings"]
