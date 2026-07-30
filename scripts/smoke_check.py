"""Fast smoke checks for local demos and jury presentations."""

from __future__ import annotations

import argparse
from pathlib import Path

from fraud_detection.config.loader import load_settings
from fraud_detection.infrastructure.database import (
    create_database_engine,
    create_session_factory,
    init_database,
)
from fraud_detection.infrastructure.model_registry import JoblibModelRegistry
from fraud_detection.infrastructure.repositories import SQLAlchemyModelVersionRepository


def main() -> None:
    """Validate configuration, database initialization, and optional model availability."""

    parser = argparse.ArgumentParser(description="Run project smoke checks")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--require-model", action="store_true")
    args = parser.parse_args()

    settings = load_settings(args.config)
    engine = create_database_engine(settings.database)
    init_database(engine)
    session_factory = create_session_factory(engine)
    versions = SQLAlchemyModelVersionRepository(session_factory).list_all()

    print(f"settings: ok ({settings.environment})")
    print("database: ok")
    print(f"model_versions: {len(versions)}")

    if args.require_model:
        metadata = JoblibModelRegistry(Path(settings.ml.model_dir)).latest_metadata()
        print(f"active_model: {metadata.model_name} {metadata.version}")
    else:
        print("active_model: skipped")


if __name__ == "__main__":
    main()
