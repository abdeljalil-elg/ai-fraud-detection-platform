"""Train and register fraud detection models."""

from __future__ import annotations

import argparse
from pathlib import Path

from fraud_detection.common.logging import setup_logging
from fraud_detection.config.loader import load_settings
from fraud_detection.ml.training import build_default_trainer


def main() -> None:
    """Run model training from a command-line entry point."""

    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    settings = load_settings(args.config)
    setup_logging(Path("config/logging.yaml"), log_level=settings.log_level)
    result = build_default_trainer(settings).train(args.data)
    print(
        "Training complete: "
        f"best_model={result.best_model_name} "
        f"version={result.best_model_version} "
        f"metrics={result.best_metrics}"
    )


if __name__ == "__main__":
    main()
