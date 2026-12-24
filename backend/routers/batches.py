"""Batch CSV/JSON intake, chunked inference, retrieval, and safe export endpoints."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response
from sqlalchemy.exc import SQLAlchemyError

from backend.database import DatabaseManager
from backend.models import Batch, utc_now
from backend.repository import (
    create_ticket_from_inference,
    get_batch_by_id,
    list_batches,
    list_tickets,
)
from backend.routers.triage import _ticket_to_response
from backend.schemas import (
    BatchDetailResponse,
    BatchListResponse,
    BatchSummaryResponse,
    ErrorResponse,
)
from backend.services.batch_service import export_tickets_to_csv, parse_batch_upload
from backend.services.inference_service import InferenceService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/batches", tags=["batches"])

INFERENCE_CHUNK_SIZE = 32


def _batch_to_response(batch: Batch) -> BatchSummaryResponse:
    return BatchSummaryResponse(
        batch_id=batch.batch_id,
        source_filename=batch.source_filename,
        file_format=batch.file_format,  # type: ignore[arg-type]
        total_rows=batch.total_rows,
        processed_rows=batch.processed_rows,
        failed_rows=batch.failed_rows,
        policy_id=batch.policy_id,
        high_risk_protection_enabled=batch.high_risk_protection_enabled,
        status=batch.status,  # type: ignore[arg-type]
        batch_metadata=batch.batch_metadata,
        created_at=batch.created_at,
        updated_at=batch.updated_at,
    )


def _raise_parse_error(exc: ValueError) -> None:
    msg = str(exc)
    if msg.startswith("size_limit:"):
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=msg.split(":", 1)[1],
        ) from exc
    if msg.startswith("unsupported_type:"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=msg.split(":", 1)[1],
        ) from exc
    detail = msg.split(":", 1)[1] if ":" in msg else msg
    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=detail) from exc


@router.post(
    "",
    response_model=BatchSummaryResponse,
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def create_batch(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    text_column: str = Form(default="text"),
) -> BatchSummaryResponse:
    """Upload CSV/JSON (<= 5 MiB, <= 1,000 rows), run batched inference, persist."""
    cfg = request.app.state.settings
    inference: InferenceService = request.app.state.inference
    db: DatabaseManager = request.app.state.db

    filename = file.filename or "upload"
    raw_bytes = await file.read(cfg.max_batch_bytes + 1)
    try:
        file_format, parsed_rows = parse_batch_upload(
            raw_bytes,
            filename=filename,
            text_column=text_column.strip() or "text",
            max_bytes=cfg.max_batch_bytes,
            max_rows=cfg.max_batch_rows,
            max_query_chars=cfg.max_query_chars,
        )
    except ValueError as exc:
        _raise_parse_error(exc)

    valid_rows = [r for r in parsed_rows if r.text is not None]
    row_errors = [{"row": r.row_index, "error": r.error} for r in parsed_rows if r.error]

    thresholds = inference.effective_thresholds_snapshot()
    predictions: list[dict[str, object]] = []
    t0 = time.perf_counter()
    # Chunked inference using the existing singleton model (never loaded per message).
    for start in range(0, len(valid_rows), INFERENCE_CHUNK_SIZE):
        chunk = [r.text for r in valid_rows[start : start + INFERENCE_CHUNK_SIZE] if r.text]
        if chunk:
            predictions.extend(await inference.predict_batch(chunk))
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_query_ms = round(total_ms / len(predictions), 2) if predictions else None

    action_counts = dict(Counter(str(p["action"]) for p in predictions))
    team_counts = dict(Counter(str(p["support_team"]) for p in predictions))
    risk_counts = dict(Counter(str(p["risk_tier"]) for p in predictions))

    try:
        with db.session_scope() as session:
            batch = Batch(
                source_filename=filename[:255],
                file_format=file_format,
                total_rows=len(parsed_rows),
                processed_rows=len(predictions),
                failed_rows=len(row_errors),
                policy_id=str(thresholds["policy_id"]),
                high_risk_protection_enabled=bool(thresholds["high_risk_protection_enabled"]),
                status="completed" if predictions or not row_errors else "failed",
                batch_metadata={
                    "by_routing_action": action_counts,
                    "by_support_team": team_counts,
                    "by_risk_tier": risk_counts,
                    "row_errors": row_errors[:100],
                    "total_inference_ms": round(total_ms, 2),
                    "avg_ms_per_query": per_query_ms,
                },
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            session.add(batch)
            session.flush()

            for row, pred in zip(valid_rows, predictions, strict=True):
                assert row.text is not None
                enriched_pred = {**pred, "latency_ms": per_query_ms}
                create_ticket_from_inference(
                    session,
                    raw_text=row.text,
                    prediction=enriched_pred,
                    policy_mode=str(thresholds["mode"]),
                    high_risk_protection_enabled=bool(thresholds["high_risk_protection_enabled"]),
                    effective_thresholds=thresholds,
                    store_raw_text=cfg.store_raw_text,
                    source="batch",
                    batch_id=batch.batch_id,
                )
            return _batch_to_response(batch)
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to persist batch results: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; batch could not be persisted.",
        ) from exc


@router.get(
    "",
    response_model=BatchListResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def get_batches(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> BatchListResponse:
    """List processed batches newest first."""
    db: DatabaseManager = request.app.state.db
    try:
        with db.session_scope() as session:
            rows, total = list_batches(session, limit=limit, offset=offset)
            return BatchListResponse(
                items=[_batch_to_response(b) for b in rows],
                total=total,
                limit=limit,
                offset=offset,
            )
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to list batches: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; batches could not be retrieved.",
        ) from exc


@router.get(
    "/{batch_id}",
    response_model=BatchDetailResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_batch_detail(
    batch_id: str,
    request: Request,
    action: str | None = Query(default=None),
    team: str | None = Query(default=None),
    risk_tier: str | None = Query(default=None),
    ticket_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> BatchDetailResponse:
    """Retrieve one batch summary and its filtered ticket rows."""
    db: DatabaseManager = request.app.state.db
    statuses = (ticket_status,) if ticket_status else None
    try:
        with db.session_scope() as session:
            batch = get_batch_by_id(session, batch_id)
            if batch is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found."
                )
            tickets, total = list_tickets(
                session,
                batch_id=batch_id,
                statuses=statuses,
                support_team=team,
                risk_tier=risk_tier,
                routing_action=action,
                limit=limit,
                offset=offset,
            )
            return BatchDetailResponse(
                batch=_batch_to_response(batch),
                items=[_ticket_to_response(t) for t in tickets],
                total=total,
                limit=limit,
                offset=offset,
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to fetch batch detail: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; batch could not be retrieved.",
        ) from exc


@router.get(
    "/{batch_id}/export",
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def export_batch(
    batch_id: str,
    request: Request,
    export_format: Literal["csv", "json"] = Query(default="csv", alias="format"),
    action: str | None = Query(default=None),
    team: str | None = Query(default=None),
    risk_tier: str | None = Query(default=None),
    ticket_status: str | None = Query(default=None, alias="status"),
) -> Response:
    """Export filtered batch tickets as formula-safe CSV or JSON."""
    db: DatabaseManager = request.app.state.db
    statuses = (ticket_status,) if ticket_status else None
    try:
        with db.session_scope() as session:
            batch = get_batch_by_id(session, batch_id)
            if batch is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found."
                )
            tickets, _ = list_tickets(
                session,
                batch_id=batch_id,
                statuses=statuses,
                support_team=team,
                risk_tier=risk_tier,
                routing_action=action,
                limit=1000,
                offset=0,
            )
            if export_format == "csv":
                csv_text = export_tickets_to_csv(tickets)
                return Response(
                    content=csv_text,
                    media_type="text/csv; charset=utf-8",
                    headers={
                        "Content-Disposition": f'attachment; filename="intentfit_{batch_id}.csv"'
                    },
                )
            return JSONResponse(
                content={
                    "batch_id": batch_id,
                    "count": len(tickets),
                    "items": [_ticket_to_response(t).model_dump(mode="json") for t in tickets],
                }
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to export batch: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; batch export failed.",
        ) from exc
