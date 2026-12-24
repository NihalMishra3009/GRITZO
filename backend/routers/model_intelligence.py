"""Read-only Model Intelligence endpoint serving versioned experimental evidence."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from backend.schemas import ErrorResponse

router = APIRouter(tags=["model-intelligence"])


@router.get(
    "/model-intelligence",
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
)
async def get_model_intelligence(request: Request) -> dict[str, Any]:
    """Return the versioned, provenance-tagged experimental evidence snapshot."""
    cfg = request.app.state.settings
    snapshot_path = cfg.configs_dir / "model_intelligence_snapshot.json"
    if not snapshot_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Model intelligence snapshot is not present. "
                "Run 'python scripts/build_model_intelligence_snapshot.py' to generate it."
            ),
        )
    return json.loads(snapshot_path.read_text(encoding="utf-8"))
