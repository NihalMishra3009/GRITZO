"""Export frontend-consumable OpenAPI 3.1 contract from the FastAPI app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.main import create_app  # noqa: E402
from backend.settings import load_settings  # noqa: E402

OUT_OPENAPI_PATH = REPO_ROOT / "docs" / "api" / "openapi.json"


def main() -> int:
    base = load_settings()
    cfg = type(base)(**{**base.__dict__, "autoload_model": False, "database_url": None})
    app = create_app(settings=cfg, predictor=None)
    schema = app.openapi()
    OUT_OPENAPI_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_OPENAPI_PATH.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    routes = sorted(schema.get("paths", {}).keys())
    print(f"Wrote {OUT_OPENAPI_PATH.relative_to(REPO_ROOT)} ({len(routes)} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
