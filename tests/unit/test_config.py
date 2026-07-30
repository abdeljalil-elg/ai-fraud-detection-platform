"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraud_detection.config.loader import load_settings


def test_load_settings_merges_yaml_and_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment variables should override YAML values."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "environment: yaml\napi:\n  username: yaml-user\n  password: yaml-password\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FRAUD_ENVIRONMENT", "test")
    monkeypatch.setenv("FRAUD_API__USERNAME", "env-user")

    settings = load_settings(config_path)

    assert settings.environment == "test"
    assert settings.api.username == "env-user"
    assert settings.api.password == "yaml-password"
