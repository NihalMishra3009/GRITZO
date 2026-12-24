"""Tests for Milestone 6B.4 Model Intelligence snapshot and API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from backend.main import create_app  # noqa: E402
from backend.settings import load_settings  # noqa: E402


def test_model_intelligence_endpoint_returns_provenance_tagged_snapshot() -> None:
    base = load_settings()
    cfg = type(base)(**{**base.__dict__, "autoload_model": False, "database_url": None})
    app = create_app(settings=cfg, predictor=None)
    with TestClient(app) as client:
        resp = client.get("/api/v1/model-intelligence")
        assert resp.status_code == 200
        data = resp.json()

    assert data["official_test_set_status"] == "sealed_never_accessed"
    assert data["missing_artifacts"] == []
    assert data["dataset_overview"]["evidence_source"] == "official_train_exploration"
    assert data["baseline_vs_selected"]["evidence_source"] == "experimental_validation"
    assert data["baseline_vs_selected"]["baseline"]["exp_id"] == "EXP-001"
    assert data["baseline_vs_selected"]["selected"]["exp_id"] == "EXP-005"
    assert data["baseline_vs_selected"]["selected"]["metrics"]["accuracy"] == 0.9155
    assert data["per_intent_performance"]["num_intents"] == 77
    assert len(data["experiment_leaderboard"]["entries"]) == 6
    assert data["calibration"]["evidence_source"] == "experimental_validation"
    assert data["uncertainty_signals"]["evidence_source"] == "experimental_validation"
    # Synthetic probes MUST be explicitly tagged as synthetic_diagnostic.
    assert data["robustness_probes"]["evidence_source"] == "synthetic_diagnostic"
    assert data["routing_optimization"]["evidence_source"] == "experimental_validation"
    assert data["high_risk_protection"]["evidence_source"] == "experimental_validation"
    assert data["inference_benchmark"]["evidence_source"] == "runtime_benchmark"
    assert len(data["limitations"]) >= 5


def test_model_intelligence_reports_404_honestly_when_snapshot_missing(tmp_path: Path) -> None:
    base = load_settings()
    cfg = type(base)(
        **{
            **base.__dict__,
            "configs_dir": tmp_path,
            "autoload_model": False,
            "database_url": None,
        }
    )
    app = create_app(settings=cfg, predictor=None)
    with TestClient(app) as client:
        resp = client.get("/api/v1/model-intelligence")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "http_404"


def test_exported_openapi_contract_matches_live_app_routes() -> None:
    base = load_settings()
    cfg = type(base)(**{**base.__dict__, "autoload_model": False, "database_url": None})
    live = create_app(settings=cfg, predictor=None).openapi()
    expected_paths = {
        "/api/v1/health",
        "/api/v1/ready",
        "/api/v1/triage",
        "/api/v1/tickets/{ticket_id}",
        "/api/v1/queue",
        "/api/v1/queue/{ticket_id}",
        "/api/v1/queue/{ticket_id}/review",
        "/api/v1/batches",
        "/api/v1/batches/{batch_id}",
        "/api/v1/batches/{batch_id}/export",
        "/api/v1/overview",
        "/api/v1/config/routing",
        "/api/v1/model-intelligence",
    }
    assert expected_paths == set(live["paths"].keys())

    # If generated locally on demand, verify it matches live app routes exactly.
    openapi_path = ROOT_DIR / "docs" / "api" / "openapi.json"
    if openapi_path.exists():
        saved = json.loads(openapi_path.read_text(encoding="utf-8"))
        assert sorted(saved["paths"].keys()) == sorted(live["paths"].keys())
