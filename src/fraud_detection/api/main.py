"""FastAPI application factory."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fraud_detection.api.dependencies import get_session_factory, get_settings
from fraud_detection.api.routes import auth, health, metrics, model, predictions
from fraud_detection.common.logging import setup_logging
from fraud_detection.infrastructure.logging_handler import attach_database_log_handler


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    settings = get_settings()
    setup_logging(Path("config/logging.yaml"), log_level=settings.log_level)

    session_factory = get_session_factory()
    attach_database_log_handler(session_factory)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="AI-powered fraud detection API with model tracking and explainability.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(auth.router)
    app.include_router(health.router)
    app.include_router(predictions.router)
    app.include_router(model.router)
    app.include_router(metrics.router)
    return app


def run() -> None:
    """Run the API with Uvicorn using configured host and port."""

    settings = get_settings()
    uvicorn.run(
        "fraud_detection.api.main:create_app",
        factory=True,
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.environment == "local",
    )


if __name__ == "__main__":
    run()
