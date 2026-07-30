"""Logging configuration helpers."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any

import yaml


def setup_logging(config_path: Path | None = None, log_level: str | None = None) -> None:
    """Configure Python logging from YAML with a safe console fallback.

    Args:
        config_path: Optional path to a logging YAML file.
        log_level: Optional level overriding the configured root level.
    """

    if config_path is not None and config_path.exists():
        with config_path.open("r", encoding="utf-8") as file:
            config: dict[str, Any] = yaml.safe_load(file) or {}
        if log_level:
            config.setdefault("root", {})["level"] = log_level.upper()
        logging.config.dictConfig(config)
        return

    logging.basicConfig(
        level=(log_level or "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger using the platform's logging namespace."""

    return logging.getLogger(name)
