"""Configuration loading from YAML and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from fraud_detection.config.settings import AppSettings


def load_settings(config_path: Path | str | None = None) -> AppSettings:
    """Load settings using defaults, YAML values, and FRAUD_* environment overrides.

    Args:
        config_path: Optional YAML configuration path.

    Returns:
        Validated application settings.
    """

    load_dotenv()
    yaml_data = _load_yaml(Path(config_path) if config_path is not None else None)
    env_data = _read_environment(prefix="FRAUD_")
    merged = _deep_merge(yaml_data, env_data)
    return AppSettings(**merged)


def _load_yaml(config_path: Path | None) -> dict[str, Any]:
    """Load a YAML configuration file if one is provided."""

    if config_path is None or not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        msg = f"Configuration file must contain a mapping: {config_path}"
        raise ValueError(msg)
    return data


def _read_environment(prefix: str) -> dict[str, Any]:
    """Read prefixed environment variables into a nested dictionary."""

    output: dict[str, Any] = {}
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        nested_key = key.removeprefix(prefix).lower()
        cursor = output
        parts = nested_key.split("__")
        for part in parts[:-1]:
            child = cursor.setdefault(part, {})
            if not isinstance(child, dict):
                child = {}
                cursor[part] = child
            cursor = child
        cursor[parts[-1]] = value
    return output


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge two dictionaries recursively, preferring values from the right side."""

    merged = dict(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
