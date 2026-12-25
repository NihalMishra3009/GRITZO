"""Tests for Phase 6B.1 FastAPI foundation, health/readiness, and offline singleton."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from routing import RoutingPolicyConfig  # noqa: E402

from backend.main import create_app  # noqa: E402
from backend.services.inference_service import InferenceService  # noqa: E402
from backend.settings import (  # noqa: E402
    compute_effective_high_risk_thresholds,
    load_settings,
)


class _FakeDb:
    is_configured = False

    def check_connectivity(self) -> tuple[bool, str | None]:
        return True, None

    def dispose(self) -> None:
        return None


class _FakePredictor:
    def __init__(self) -> None:
        self.device = "cpu"
        self.policy = RoutingPolicyConfig.load(ROOT_DIR / "configs" / "policy_balanced_980.json")

    def predict(self, text: str) -> dict[str, Any]:
        return {"input_text": text, "predicted_intent": "activate_my_card", "action": "auto_handle"}

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.predict(t) for t in texts]


def test_max_preset_override_never_relaxes_strict_policy() -> None:
    # Balanced (0.920 / 0.850) + proposed (0.970 / 0.940) -> both raised.
    assert compute_effective_high_risk_thresholds(
        preset_auto_min_msp=0.920,
        preset_auto_min_margin=0.850,
        enabled=True,
    ) == (0.970, 0.940)

    # Strict (0.965 / 0.975) + proposed (0.970 / 0.940) -> keeps stricter margin 0.975!
    assert compute_effective_high_risk_thresholds(
        preset_auto_min_msp=0.965,
        preset_auto_min_margin=0.975,
        enabled=True,
    ) == (0.970, 0.975)

    assert compute_effective_high_risk_thresholds(
        preset_auto_min_msp=0.920,
        preset_auto_min_margin=0.850,
        enabled=False,
    ) == (None, None)


def test_health_and_ready_with_injected_predictor() -> None:
    cfg = load_settings()
    app = create_app(settings=cfg, predictor=_FakePredictor(), db_manager=_FakeDb())
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        payload = r_health.json()
        assert payload["status"] == "ok"
        assert payload["model_loaded"] is True
        assert payload["db_connected"] is True
        assert payload["active_policy_id"] == "POLICY-BALANCED-980"
        assert payload["store_raw_text"] is False

        r_ready = client.get("/api/v1/ready")
        assert r_ready.status_code == 200

        # Unknown route uses consistent error envelope.
        r_404 = client.get("/api/v1/does-not-exist")
        assert r_404.status_code == 404
        assert "error" in r_404.json()
        assert r_404.json()["error"]["code"] == "http_404"


def test_ready_returns_503_when_model_not_loaded() -> None:
    base = load_settings()
    cfg = type(base)(**{**base.__dict__, "autoload_model": False, "database_url": None})
    app = create_app(settings=cfg, predictor=None)
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "degraded"
        assert r_health.json()["model_loaded"] is False
        assert r_health.json()["db_connected"] is False

        r_ready = client.get("/api/v1/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["error"]["code"] == "service_not_ready"


def test_cors_allows_configured_localhost_origin_only() -> None:
    cfg = load_settings()
    app = create_app(settings=cfg, predictor=_FakePredictor())
    with TestClient(app) as client:
        ok = client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        blocked = client.options(
            "/api/v1/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert blocked.headers.get("access-control-allow-origin") is None


def test_real_offline_singleton_inference_and_hot_policy_swap() -> None:
    cfg = load_settings()
    ckpt = (
        ROOT_DIR / "checkpoints" / "sujal_candidate" / "oe_cf_001" / "best"
        if cfg.model_profile == "oe_cf_001"
        else ROOT_DIR / "checkpoints" / "exp005_e8_lr5e5" / "best"
    )
    if not ckpt.exists():
        pytest.skip(f"Active profile checkpoint not available locally: {ckpt}")

    expected_model = "OE-CF-001" if cfg.model_profile == "oe_cf_001" else "EXP-005"
    expected_cal = "CAL-OE-CF-001" if cfg.model_profile == "oe_cf_001" else "CAL-001"

    svc = InferenceService(cfg)
    svc.load()
    assert svc.is_loaded is True
    snap = svc.health_snapshot()
    assert snap["model_id"] == expected_model
    assert snap["calibration_ref"] == expected_cal
    assert snap["offline_mode"] is True

    # Hot-swap to strict + high-risk protection keeps the exact same predictor object.
    pred_ref = svc._predictor
    updated = svc.apply_policy(mode="strict", high_risk_protection_enabled=True)
    assert svc._predictor is pred_ref
    assert updated.policy_id == "POLICY-STRICT-990"
    assert updated.selected_model == expected_model
    assert updated.calibration_ref == expected_cal
    assert updated.high_risk_auto_min_msp == pytest.approx(0.970)
    assert updated.high_risk_auto_min_margin == pytest.approx(0.975)

    # Restore balanced and verify real inference works through FastAPI health/service.
    svc.apply_policy(mode="balanced", high_risk_protection_enabled=False)
    app = create_app(settings=cfg, predictor=svc._predictor, db_manager=_FakeDb())
    with TestClient(app) as client:
        r = client.get("/api/v1/ready")
        assert r.status_code == 200
        assert r.json()["active_policy_id"] == "POLICY-BALANCED-980"

    out = svc._predict_sync("My new debit card arrived today, how do I activate it?")
    assert out["predicted_intent"] == "activate_my_card"
    assert out["support_team"] == "cards_fulfillment"
    assert out["latency_ms"] >= 0.0


def test_explicit_exp005_rollback_profile_resolves_cleanly() -> None:
    exp_ckpt = ROOT_DIR / "checkpoints" / "exp005_e8_lr5e5" / "best"
    if not exp_ckpt.exists():
        pytest.skip("EXP-005 rollback checkpoint not available locally.")

    base = load_settings()
    rollback_cfg = type(base)(**{**base.__dict__, "model_profile": "exp005"})
    svc = InferenceService(rollback_cfg)
    ckpt_dir, model_id, cal_ref, temp = svc._resolve_profile()
    assert ckpt_dir == exp_ckpt
    assert model_id is None
    assert cal_ref is None
    assert temp is None

    oe_ckpt = ROOT_DIR / "checkpoints" / "sujal_candidate" / "oe_cf_001" / "best"
    if oe_ckpt.exists():
        oe_cfg = type(base)(**{**base.__dict__, "model_profile": "oe_cf_001"})
        oe_svc = InferenceService(oe_cfg)
        oe_dir, oe_model, oe_cal, oe_temp = oe_svc._resolve_profile()
        assert oe_dir == oe_ckpt
        assert oe_model == "OE-CF-001"
        assert oe_cal == "CAL-OE-CF-001"
        assert oe_temp == pytest.approx(1.364035, abs=1e-5)
