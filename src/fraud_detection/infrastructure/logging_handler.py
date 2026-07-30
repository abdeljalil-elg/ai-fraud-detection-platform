"""Database-backed logging handler."""

from __future__ import annotations

import logging
from typing import Any

from fraud_detection.infrastructure.database import SessionFactory
from fraud_detection.infrastructure.repositories import SQLAlchemyLogRepository


class SQLAlchemyLogHandler(logging.Handler):
    """Persist Python log records into the logs table."""

    def __init__(self, session_factory: SessionFactory, level: int = logging.WARNING) -> None:
        super().__init__(level=level)
        self._repository = SQLAlchemyLogRepository(session_factory)

    def emit(self, record: logging.LogRecord) -> None:
        """Persist a log record while never interrupting application flow."""

        try:
            context: dict[str, Any] = {
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno,
            }
            if record.exc_info:
                context["exception"] = self.formatException(record.exc_info)
            self._repository.save(
                level=record.levelname,
                logger=record.name,
                message=record.getMessage(),
                context=context,
            )
        except Exception:
            self.handleError(record)


def attach_database_log_handler(session_factory: SessionFactory) -> None:
    """Attach a database log handler once to the fraud_detection logger."""

    logger = logging.getLogger("fraud_detection")
    if any(isinstance(handler, SQLAlchemyLogHandler) for handler in logger.handlers):
        return
    handler = SQLAlchemyLogHandler(session_factory=session_factory)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(handler)
