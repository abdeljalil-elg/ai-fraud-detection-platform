"""Initialize the SQLite database and write a startup log entry."""

from __future__ import annotations

import argparse
from pathlib import Path

from fraud_detection.config.loader import load_settings
from fraud_detection.infrastructure.database import (
    create_database_engine,
    create_session_factory,
    init_database,
)
from fraud_detection.infrastructure.repositories import SQLAlchemyLogRepository


def main() -> None:
    """Create database tables and seed an operational log entry."""

    parser = argparse.ArgumentParser(description="Initialize fraud detection database")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    args = parser.parse_args()

    settings = load_settings(args.config)
    engine = create_database_engine(settings.database)
    init_database(engine)
    repository = SQLAlchemyLogRepository(create_session_factory(engine))
    repository.save(
        level="INFO",
        logger=__name__,
        message="Database initialized",
        context={"environment": settings.environment},
    )
    print("Database initialized")


if __name__ == "__main__":
    main()
