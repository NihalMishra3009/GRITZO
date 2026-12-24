"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from backend.schemas import ErrorResponse, HealthResponse
from backend.services.inference_service import InferenceService

router = APIRouter(tags=["health"])


def _get_service(request: Request) -> InferenceService:
    return request.app.state.inference


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return service health metadata (always 200 if process is alive)."""
    return HealthResponse(**_get_service(request).health_snapshot())


@router.get(
    "/ready",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def ready(request: Request) -> HealthResponse | JSONResponse:
    """Return 200 only when the offline model singleton is loaded and ready."""
    snap = _get_service(request).health_snapshot()
    if not snap["model_loaded"]:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "code": "model_not_ready",
                    "message": "Inference model is not loaded yet or failed to initialize.",
                    "details": {"startup_error": snap["startup_error"]},
                }
            },
        )
    return HealthResponse(**snap)
