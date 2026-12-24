"""Milestone 6B.5: comprehensive backend E2E, upload-limit, concurrency & latency verification."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from backend.database import build_engine  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.services.inference_service import InferenceService  # noqa: E402
from backend.settings import load_settings  # noqa: E402


def _safe_test_pg_url() -> str | None:
    url = os.environ.get("TEST_DATABASE_URL") or load_settings().test_database_url
    if not url:
        return None
    db_name = urlparse(url.replace("postgresql+psycopg://", "postgresql://")).path.lstrip("/")
    if not db_name.endswith("_test"):
        raise RuntimeError(f"Refusing destructive tests against non-test DB '{db_name}'.")
    return url


def test_batch_upload_http_error_limits_and_sanitized_errors() -> None:
    base = load_settings()
    cfg = type(base)(
        **{
            **base.__dict__,
            "database_url": None,
            "autoload_model": False,
            "max_batch_bytes": 64,
            "max_batch_rows": 3,
        }
    )
    app = create_app(settings=cfg, predictor=None)
    with TestClient(app) as client:
        # > max_batch_bytes -> 413
        r_413 = client.post(
            "/api/v1/batches",
            files={"file": ("big.csv", io.BytesIO(b"x" * 100), "text/csv")},
        )
        assert r_413.status_code == 413
        assert "error" in r_413.json()

        # Unsupported extension -> 415
        r_415 = client.post(
            "/api/v1/batches",
            files={"file": ("bad.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert r_415.status_code == 415

        # > max_batch_rows -> 422
        r_422 = client.post(
            "/api/v1/batches",
            files={
                "file": ("many.json", io.BytesIO(json.dumps(["a", "b", "c", "d"]).encode()), "json")
            },
        )
        assert r_422.status_code == 422


def test_real_api_level_latency_and_concurrent_policy_switch() -> None:
    pg_url = _safe_test_pg_url()
    ckpt = ROOT_DIR / "checkpoints" / "exp005_e8_lr5e5" / "best"
    if pg_url is None or not ckpt.exists():
        pytest.skip("TEST_DATABASE_URL or EXP-005 checkpoint unavailable.")

    alembic_cfg = Config(str(ROOT_DIR / "alembic.ini"))
    alembic_cfg.attributes["db_url"] = pg_url
    command.upgrade(alembic_cfg, "head")

    engine = build_engine(pg_url)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "TRUNCATE TABLE ticket_reviews, tickets, batches, routing_config_history"
            )
        base = load_settings()
        cfg = type(base)(
            **{
                **base.__dict__,
                "database_url": pg_url,
                "autoload_model": False,
                "store_raw_text": False,
            }
        )
        svc = InferenceService(cfg)
        svc.load()
        assert svc.is_loaded is True

        app = create_app(settings=cfg, predictor=svc._predictor, db_engine=engine)
        with TestClient(app) as client:
            assert client.get("/api/v1/ready").status_code == 200
            # Warmup
            client.post("/api/v1/triage", json={"text": "How do I activate my new card?"})

            # Measure real API-level end-to-end latency (HTTP + DistilBERT + PG write).
            queries = [
                "My new debit card arrived today, how do I activate it?",
                "I noticed a card payment I do not recognize on my statement.",
                "atm ate my crd pls help me get it bck",
                "Can you recommend a good Italian restaurant near the airport?",
            ]
            latencies_ms: list[float] = []
            for i in range(16):
                q = queries[i % len(queries)]
                t0 = time.perf_counter()
                r = client.post("/api/v1/triage", json={"text": q})
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 200
                body = r.json()
                assert body["raw_text_stored"] is False
                assert body["action"] != "out_of_scope_reject"

            arr = np.asarray(latencies_ms)
            # Sanity assertion: API round-trip completes well under 500ms/query on GPU/local PG.
            assert float(np.percentile(arr, 95)) < 500.0

            # Concurrent triage + live policy switch must never fail or reload weights.
            pred_id = id(app.state.inference._predictor)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        client.post,
                        "/api/v1/triage",
                        json={"text": "How do I activate my card?"},
                    )
                    for _ in range(6)
                ]
                futs.append(
                    pool.submit(
                        client.put,
                        "/api/v1/config/routing",
                        json={"mode": "efficiency", "high_risk_protection_enabled": True},
                    )
                )
                for f in futs:
                    assert f.result().status_code == 200
            assert id(app.state.inference._predictor) == pred_id
            assert client.get("/api/v1/config/routing").json()["active_mode"] == "efficiency"
    finally:
        engine.dispose()
