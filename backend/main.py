"""IntentFit FastAPI application entrypoint (Phase 6B.2)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.database import DatabaseManager
from backend.repository import get_latest_config_change
from backend.routers import (
    batches,
    health,
    model_intelligence,
    overview,
    queue,
    routing_config,
    triage,
    voice,
)
from backend.services.inference_service import InferenceService, PredictorProtocol
from backend.services.multilingual_bridge import TranslatorProtocol
from backend.settings import BackendSettings, load_settings

logger = logging.getLogger(__name__)


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            }
        },
    )


def create_app(
    *,
    settings: BackendSettings | None = None,
    predictor: PredictorProtocol | None = None,
    translator: TranslatorProtocol | None = None,
    db_engine: Engine | None = None,
    db_manager: Any | None = None,
) -> FastAPI:
    """Create a configured FastAPI instance with singleton model and PG pool."""
    cfg = settings or load_settings()
    inference_service = InferenceService(cfg, predictor=predictor, translator=translator)
    owned_db = db_manager is None
    resolved_db = db_manager if db_manager is not None else DatabaseManager(cfg, engine=db_engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.inference = inference_service
        app.state.db = resolved_db
        if predictor is None and cfg.autoload_model:
            inference_service.load()
        # Restore last persisted routing policy on startup without reloading weights.
        if inference_service.is_loaded and resolved_db.is_configured:
            try:
                with resolved_db.session_scope() as session:
                    latest = get_latest_config_change(session)
                    if latest is not None:
                        inference_service.apply_policy(
                            mode=latest.mode,
                            high_risk_protection_enabled=latest.high_risk_protection_enabled,
                        )
                        logger.info(
                            "Restored persisted routing policy: mode=%s high_risk=%s",
                            latest.mode,
                            latest.high_risk_protection_enabled,
                        )
            except (SQLAlchemyError, RuntimeError) as exc:
                logger.warning(
                    "Could not restore persisted routing config (%s); using default.",
                    type(exc).__name__,
                )
        yield
        if owned_db and db_engine is None:
            resolved_db.dispose()

    app = FastAPI(
        title="IntentFit API",
        version="0.3.0",
        description="Local-first fintech support intent routing console API.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.inference = inference_service
    app.state.db = resolved_db

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Omit raw input echo to avoid leaking sensitive customer text.
        sanitized = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "validation_error",
            "Request payload failed validation.",
            {"issues": sanitized},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(
            exc.status_code,
            f"http_{exc.status_code}",
            str(exc.detail),
        )

    @app.exception_handler(RuntimeError)
    async def _handle_runtime_error(_: Request, exc: RuntimeError) -> JSONResponse:
        logger.error("Runtime error: %s", type(exc).__name__)
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "service_unavailable",
            "Requested runtime service is currently unavailable.",
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", type(exc).__name__)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "internal_error",
            "An unexpected internal error occurred.",
        )

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(triage.router, prefix="/api/v1")
    app.include_router(queue.router, prefix="/api/v1")
    app.include_router(batches.router, prefix="/api/v1")
    app.include_router(overview.router, prefix="/api/v1")
    app.include_router(routing_config.router, prefix="/api/v1")
    app.include_router(model_intelligence.router, prefix="/api/v1")
    app.include_router(voice.router, prefix="/api/voice")
    return app


app = create_app()
