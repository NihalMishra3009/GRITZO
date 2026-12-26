"""Unit and offline benchmark tests for the opt-in Devanagari HI/MR bridge."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
from routing import RoutingPolicyConfig

from backend.main import create_app
from backend.models import Ticket
from backend.services.inference_service import InferenceService
from backend.services.multilingual_bridge import (
    DevanagariBridge,
    OfflineUnavailableTranslator,
    apply_bridge_guardrail,
    detect_devanagari_script,
)
from backend.settings import BackendSettings

ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_policy(
    *,
    auto_min_msp: float = 0.92,
    auto_min_margin: float = 0.85,
    high_risk_auto_min_msp: float | None = 0.97,
    high_risk_auto_min_margin: float | None = 0.94,
) -> RoutingPolicyConfig:
    return RoutingPolicyConfig(
        policy_id="POLICY-BALANCED-980",
        selected_model="OE-CF-001",
        calibration_ref="CAL-OE-CF-001",
        temperature=1.364035,
        oos_energy_threshold=-4.3022,
        auto_min_msp=auto_min_msp,
        auto_min_margin=auto_min_margin,
        clarify_min_msp=0.55,
        clarify_min_margin=0.25,
        top_k=3,
        high_risk_auto_min_msp=high_risk_auto_min_msp,
        high_risk_auto_min_margin=high_risk_auto_min_margin,
    )


def _make_settings(**overrides: Any) -> BackendSettings:
    defaults: dict[str, Any] = {
        "repo_root": ROOT_DIR,
        "configs_dir": ROOT_DIR / "configs",
        "checkpoints_dir": ROOT_DIR / "checkpoints",
        "data_dir": ROOT_DIR / "data",
        "database_url": None,
        "autoload_model": False,
        "store_raw_text": False,
        "offline_mode": True,
        "multilingual_bridge_enabled": False,
    }
    defaults.update(overrides)
    return BackendSettings(**defaults)


class _DictTranslator:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping
        self.calls: list[str] = []

    def translate_to_english(self, text: str) -> str:
        self.calls.append(text)
        return self._mapping[text]


class _FakePredictor:
    def __init__(
        self, policy: RoutingPolicyConfig, response_map: dict[str, dict[str, Any]]
    ) -> None:
        self.policy = policy
        self.device = "cpu"
        self.response_map = response_map
        self.seen_inputs: list[str] = []

    def predict(self, text: str) -> dict[str, Any]:
        self.seen_inputs.append(text)
        base: dict[str, Any] = {
            "action": "auto_handle",
            "reason_code": "high_confidence_clear_margin",
            "predicted_intent": "activate_my_card",
            "support_team": "cards_fulfillment",
            "risk_tier": "low",
            "calibrated_confidence": 0.985,
            "top1_top2_margin": 0.97,
            "normalized_entropy": 0.05,
            "energy": -7.5,
            "top_k_candidates": [
                {
                    "intent": "activate_my_card",
                    "probability": 0.985,
                    "support_team": "cards_fulfillment",
                    "risk_tier": "low",
                }
            ],
            "requires_human_review": False,
            "explanation": "Auto-routed.",
            "limitation_note": "Single-label classifier.",
            "policy_id": self.policy.policy_id,
            "model_id": self.policy.selected_model,
            "temperature": self.policy.temperature,
        }
        base.update(self.response_map.get(text, {}))
        return base

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.predict(t) for t in texts]


def test_devanagari_detector_vs_hinglish_and_english() -> None:
    # Hindi & Marathi Devanagari must trigger
    assert detect_devanagari_script("मेरा कार्ड खो गया है") is True
    assert detect_devanagari_script("माझं कार्ड हरवलं आहे") is True
    assert detect_devanagari_script("आज पुणे का मौसम कैसा है") is True
    assert detect_devanagari_script("मला माझ्या कार्डचा पिन बदलायचा आहे") is True

    # English & Romanized Hinglish must be strictly excluded
    assert detect_devanagari_script("I lost my debit card today") is False
    assert detect_devanagari_script("mere account se paisa kat gaya") is False
    assert detect_devanagari_script("mera card kho gaya hai") is False
    assert detect_devanagari_script("CARD DECLINED pls help") is False
    assert detect_devanagari_script("a") is False
    assert detect_devanagari_script("") is False


def test_bridge_disabled_by_default_is_noop() -> None:
    cfg = _make_settings()
    assert cfg.multilingual_bridge_enabled is False

    hi_text = "मेरा कार्ड खो गया है"
    translator = _DictTranslator({hi_text: "I lost my card"})
    predictor = _FakePredictor(_make_policy(), {})
    svc = InferenceService(cfg, predictor=predictor, translator=translator)

    import anyio

    result = anyio.run(svc.predict, hi_text)
    assert translator.calls == []
    assert predictor.seen_inputs == [hi_text]
    assert result["bridge_active"] is False
    assert result["translated_from_script"] is None


def test_bridge_offline_failure_falls_back_safely_without_500() -> None:
    hi_text = "रिफंड अभी तक नहीं आया"
    cfg = _make_settings(multilingual_bridge_enabled=True)
    predictor = _FakePredictor(_make_policy(), {})
    app = create_app(
        settings=cfg,
        predictor=predictor,
        translator=OfflineUnavailableTranslator(),
    )
    client = TestClient(app)

    resp = client.post("/api/v1/triage", json={"text": hi_text, "persist_ticket": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "human_escalate"
    assert body["requires_human_review"] is True
    assert body["reason_code"] == "multilingual_translation_unavailable"
    assert body["bridge_active"] is False
    assert body["translated_from_script"] is None
    assert hi_text not in body["explanation"]


def test_bridge_borderline_confidence_downgrades_auto_handle() -> None:
    policy = _make_policy()
    bridge = DevanagariBridge(
        enabled=True,
        translator=_DictTranslator(
            {
                "रिफंड अभी तक नहीं आया": "Refund has not arrived yet",
                "मेरा कार्ड खो गया है": "I lost my card",
                "मेरा नया कार्ड कैसे एक्टिवेट करूं": "How do I activate my new card",
            }
        ),
    )

    # Medium-risk borderline -> clarify_with_top_k
    med_pred = {
        "action": "auto_handle",
        "risk_tier": "medium",
        "calibrated_confidence": 0.93,  # >= 0.92 preset, < 0.95 buffered
        "top1_top2_margin": 0.90,
        "requires_human_review": False,
        "reason_code": "high_confidence_clear_margin",
        "explanation": "Auto.",
    }
    med_out = apply_bridge_guardrail(med_pred, bridge.prepare("रिफंड अभी तक नहीं आया"), policy)
    assert med_out["action"] == "clarify_with_top_k"
    assert med_out["requires_human_review"] is True
    assert med_out["reason_code"] == "translated_borderline_clarify"
    assert med_out["bridge_active"] is True
    assert med_out["translated_from_script"] == "devanagari"

    # High-risk borderline -> human_escalate
    hr_pred = {
        "action": "auto_handle",
        "risk_tier": "high",
        "calibrated_confidence": 0.975,  # >= 0.97 HR cutoff, < 0.985 buffered
        "top1_top2_margin": 0.965,
        "requires_human_review": False,
        "reason_code": "high_confidence_clear_margin",
        "explanation": "Auto.",
    }
    hr_out = apply_bridge_guardrail(hr_pred, bridge.prepare("मेरा कार्ड खो गया है"), policy)
    assert hr_out["action"] == "human_escalate"
    assert hr_out["requires_human_review"] is True
    assert hr_out["reason_code"] == "translated_borderline_high_risk_escalate"

    # Clear high-confidence low-risk stays auto_handle with badge metadata
    ok_pred = {
        "action": "auto_handle",
        "risk_tier": "low",
        "calibrated_confidence": 0.99,
        "top1_top2_margin": 0.98,
        "requires_human_review": False,
        "reason_code": "high_confidence_clear_margin",
        "explanation": "Auto.",
    }
    ok_out = apply_bridge_guardrail(
        ok_pred, bridge.prepare("मेरा नया कार्ड कैसे एक्टिवेट करूं"), policy
    )
    assert ok_out["action"] == "auto_handle"
    assert ok_out["bridge_active"] is True
    assert ok_out["translated_from_script"] == "devanagari"


class _FakeSession:
    def __init__(self, store: dict[str, Ticket]) -> None:
        self._store = store

    def add(self, obj: Ticket) -> None:
        if not obj.ticket_id:
            obj.ticket_id = str(uuid4())
        self._store[obj.ticket_id] = obj

    def flush(self) -> None:
        pass

    def get(self, model: type[Ticket], key: str) -> Ticket | None:
        del model
        return self._store.get(key)


class _FakeDbManager:
    is_configured = True

    def __init__(self) -> None:
        self.store: dict[str, Ticket] = {}

    @contextmanager
    def session_scope(self):
        yield _FakeSession(self.store)

    def dispose(self) -> None:
        pass


def test_bridge_store_raw_text_false_persists_neither_devanagari_nor_english() -> None:
    hi_text = "मेरा नया कार्ड कैसे एक्टिवेट करूं"
    en_text = "How do I activate my new card"
    cfg = _make_settings(multilingual_bridge_enabled=True, store_raw_text=False)
    db = _FakeDbManager()
    translator = _DictTranslator({hi_text: en_text})
    predictor = _FakePredictor(_make_policy(), {en_text: {"calibrated_confidence": 0.99}})
    app = create_app(settings=cfg, predictor=predictor, translator=translator, db_manager=db)
    client = TestClient(app)

    resp = client.post("/api/v1/triage", json={"text": hi_text, "persist_ticket": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["raw_text_stored"] is False
    assert body["bridge_active"] is True
    assert body["translated_from_script"] == "devanagari"
    assert body["ticket_id"] is not None

    ticket = db.store[body["ticket_id"]]
    assert ticket.stored_text is None
    serialized = json.dumps(ticket.prediction_metadata)
    assert hi_text not in serialized
    assert en_text not in serialized
    assert hi_text not in ticket.explanation
    assert en_text not in ticket.explanation

    fetch_resp = client.get(f"/api/v1/tickets/{body['ticket_id']}")
    assert fetch_resp.status_code == 200
    raw_json = fetch_resp.text
    assert hi_text not in raw_json
    assert en_text not in raw_json
    assert fetch_resp.json()["stored_text"] is None


def test_multilingual_hi_mr_benchmark_fixture_offline() -> None:
    bench_path = ROOT_DIR / "configs" / "multilingual_hi_mr_benchmark.jsonl"
    rows = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 12
    assert sum(1 for r in rows if r["language"] == "hi") == 6
    assert sum(1 for r in rows if r["language"] == "mr") == 6

    offline_map: dict[str, str] = {}
    response_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        en = f"translated::{row['probe_id']}"
        offline_map[row["text"]] = en
        if row["expected_intent"] is None:
            response_map[en] = {
                "action": "suspected_oos_review",
                "reason_code": "high_energy_suspected_oos_review",
                "predicted_intent": "why_verify_identity",
                "support_team": "account_kyc_access",
                "risk_tier": "low",
                "calibrated_confidence": 0.22,
                "top1_top2_margin": 0.08,
                "energy": -2.8,
                "requires_human_review": True,
            }
        else:
            response_map[en] = {
                "action": "auto_handle",
                "predicted_intent": row["expected_intent"],
                "support_team": row["expected_team"],
                "risk_tier": row["risk_tier"],
                "calibrated_confidence": 0.99,
                "top1_top2_margin": 0.98,
                "requires_human_review": False,
            }

    cfg = _make_settings(multilingual_bridge_enabled=True)
    translator = _DictTranslator(offline_map)
    predictor = _FakePredictor(_make_policy(), response_map)
    svc = InferenceService(cfg, predictor=predictor, translator=translator)

    import anyio

    for row in rows:
        res = anyio.run(svc.predict, row["text"])
        assert res["bridge_active"] is True
        assert res["translated_from_script"] == "devanagari"
        if row["expected_intent"] is None:
            assert res["action"] == "suspected_oos_review"
            assert res["requires_human_review"] is True
        else:
            assert res["predicted_intent"] == row["expected_intent"]
            assert res["support_team"] == row["expected_team"]
            assert res["risk_tier"] == row["risk_tier"]

    # Confirm frozen 13-route OpenAPI contract unchanged
    app = create_app(settings=cfg, predictor=predictor, translator=translator)
    paths = set(app.openapi()["paths"].keys())
    assert len(paths) == 13
    assert all(p.startswith("/api/v1/") for p in paths)
