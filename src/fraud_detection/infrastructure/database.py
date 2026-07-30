"""Database engine and session management."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from fraud_detection.config.settings import DatabaseSettings
from fraud_detection.infrastructure.orm import Base

SessionFactory = sessionmaker[Session]


def create_database_engine(settings: DatabaseSettings) -> Engine:
    """Create a SQLAlchemy engine from typed database settings."""

    connect_args = {"check_same_thread": False} if settings.url.startswith("sqlite") else {}
    return create_engine(settings.url, echo=settings.echo, future=True, connect_args=connect_args)


def create_session_factory(engine: Engine) -> SessionFactory:
    """Create a configured SQLAlchemy session factory."""

    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_database(engine: Engine) -> None:
    """Create database tables if they do not already exist."""

    Base.metadata.create_all(bind=engine)


@contextmanager
def session_scope(session_factory: SessionFactory) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session."""

    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
