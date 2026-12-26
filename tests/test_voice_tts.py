"""Tests for the optional server-side ElevenLabs voice TTS routes."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.settings import BackendSettings

ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_settings() -> BackendSettings:
    return BackendSettings(
        repo_root=ROOT_DIR,
        configs_dir=ROOT_DIR / "configs",
        checkpoints_dir=ROOT_DIR / "checkpoints",
        data_dir=ROOT_DIR / "data",
        database_url=None,
        autoload_model=False,
    )


class _DummyResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _DummyResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_voice_status_unconfigured(monkeypatch) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    app = create_app(settings=_make_settings(), predictor=None)
    client = TestClient(app)
    resp = client.get("/api/voice/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["elevenlabs_configured"] is False
    assert body["tones"] == ["concise", "operational", "support"]


def test_voice_tts_returns_503_when_unconfigured(monkeypatch) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    app = create_app(settings=_make_settings(), predictor=None)
    client = TestClient(app)
    resp = client.post(
        "/api/voice/tts",
        json={"text": "Routed to activate my card.", "tone": "concise"},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "elevenlabs_not_configured"


def test_voice_tts_returns_audio_when_configured_and_mocked(monkeypatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice123")
    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: int = 12) -> _DummyResponse:
        captured["url"] = req.full_url
        captured["api_key"] = req.get_header("Xi-api-key")
        captured["timeout"] = timeout
        captured["body"] = json.loads((req.data or b"{}").decode("utf-8"))
        return _DummyResponse(b"ID3fake-mp3-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    app = create_app(settings=_make_settings(), predictor=None)
    client = TestClient(app)
    resp = client.post("/api/voice/tts", json={"text": "Grounded reply.", "tone": "operational"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mpeg"
    assert resp.content == b"ID3fake-mp3-bytes"
    assert captured["url"] == "https://api.elevenlabs.io/v1/text-to-speech/voice123"
    assert captured["api_key"] == "test-key-not-real"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["voice_settings"] == {
        "stability": 0.7,
        "similarity_boost": 0.75,
        "style": 0.0,
        "use_speaker_boost": False,
        "speed": 1.0,
    }


def test_voice_tts_returns_503_on_upstream_error(monkeypatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key-not-real")

    def failing_urlopen(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    app = create_app(settings=_make_settings(), predictor=None)
    client = TestClient(app)
    resp = client.post("/api/voice/tts", json={"text": "Grounded reply.", "tone": "support"})
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "elevenlabs_unavailable"


def test_voice_routes_do_not_alter_13_route_openapi_contract() -> None:
    app = create_app(settings=_make_settings(), predictor=None)
    paths = set(app.openapi()["paths"].keys())
    assert len(paths) == 13
    assert all(p.startswith("/api/v1/") for p in paths)
    assert not any(p.startswith("/api/voice") for p in paths)


class _StubPredictor:
    model_id = "OE-CF-001"

    def __init__(self) -> None:
        from routing import RoutingPolicyConfig

        self.policy = RoutingPolicyConfig(
            policy_id="POLICY-BALANCED-980",
            selected_model="OE-CF-001",
            calibration_ref="CAL-OE-CF-001",
            temperature=1.364035,
            oos_energy_threshold=-4.3022,
            auto_min_msp=0.92,
            auto_min_margin=0.85,
            clarify_min_msp=0.55,
            clarify_min_margin=0.25,
            top_k=3,
        )

    def predict(self, text: str) -> dict[str, object]:
        return {
            "predicted_intent": "lost_or_stolen_card",
            "support_team": "fraud_disputes_security",
            "risk_tier": "high",
            "action": "auto_handle",
            "reason_code": "auto_confident",
            "explanation": f"Routed {len(text)} chars.",
            "requires_human_review": False,
            "calibrated_confidence": 0.991,
            "top1_top2_margin": 0.981,
            "normalized_entropy": 0.04,
            "energy": -6.2,
            "uncertainty_signals": {
                "msp_uncertainty": 0.009,
                "margin_uncertainty": 0.019,
                "energy": -6.2,
            },
            "top_k_candidates": [
                {
                    "intent": "lost_or_stolen_card",
                    "probability": 0.991,
                    "support_team": "fraud_disputes_security",
                    "risk_tier": "high",
                }
            ],
            "policy_id": "POLICY-BALANCED-980",
            "policy_mode": "balanced",
            "high_risk_protection_enabled": True,
            "model_id": "OE-CF-001",
            "temperature": 1.364035,
            "effective_thresholds": {},
            "limitation_note": "Read-only test stub.",
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, object]]:
        return [self.predict(t) for t in texts]


class _StubHindiTranslator:
    def translate_to_english(self, text: str) -> str:
        del text
        return "I lost my debit card"


def test_voice_turn_translates_devanagari_and_returns_three_stages() -> None:
    settings = BackendSettings(
        repo_root=ROOT_DIR,
        configs_dir=ROOT_DIR / "configs",
        checkpoints_dir=ROOT_DIR / "checkpoints",
        data_dir=ROOT_DIR / "data",
        database_url=None,
        autoload_model=False,
        multilingual_bridge_enabled=True,
    )
    app = create_app(
        settings=settings,
        predictor=_StubPredictor(),
        translator=_StubHindiTranslator(),
    )
    client = TestClient(app)
    resp = client.post(
        "/api/voice/turn",
        json={"transcript": "मेरा कार्ड खो गया है", "src_lang": "hin_Deva"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_transcript"] == "मेरा कार्ड खो गया है"
    assert body["translated_english"] == "I lost my debit card"
    assert body["bridge_status"] == "ok"
    assert body["bridge_active"] is True
    assert body["translated_from_script"] == "devanagari"
    assert body["src_lang"] == "hin_Deva"
    assert "lost or stolen card" in body["model_response"]
    assert body["routing_decision"]["predicted_intent"] == "lost_or_stolen_card"


class _EmptyTranslator:
    def translate_to_english(self, text: str) -> str:
        del text
        return "   "


def test_voice_turn_flags_degraded_offline_on_empty_translation() -> None:
    settings = BackendSettings(
        repo_root=ROOT_DIR,
        configs_dir=ROOT_DIR / "configs",
        checkpoints_dir=ROOT_DIR / "checkpoints",
        data_dir=ROOT_DIR / "data",
        database_url=None,
        autoload_model=False,
        multilingual_bridge_enabled=True,
    )
    app = create_app(
        settings=settings,
        predictor=_StubPredictor(),
        translator=_EmptyTranslator(),
    )
    client = TestClient(app)
    resp = client.post(
        "/api/voice/turn",
        json={"transcript": "माझे कार्ड हरवले आहे", "src_lang": "mar_Deva"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["translated_english"] is None
    assert body["bridge_status"] == "degraded_offline"
    assert body["bridge_active"] is False
    assert body["routing_decision"]["action"] == "human_escalate"
    assert body["routing_decision"]["reason_code"] == "multilingual_translation_unavailable"


def test_voice_turn_persists_customer_ticket_without_storing_raw_text(monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    captured: dict[str, object] = {}

    class _FakeDb:
        @contextmanager
        def session_scope(self):
            yield object()

    def _fake_create_ticket(_session, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(ticket_id="TKT-CUST-9001")

    monkeypatch.setattr(
        "backend.routers.voice.create_ticket_from_inference",
        _fake_create_ticket,
    )

    settings = BackendSettings(
        repo_root=ROOT_DIR,
        configs_dir=ROOT_DIR / "configs",
        checkpoints_dir=ROOT_DIR / "checkpoints",
        data_dir=ROOT_DIR / "data",
        offline_mode=True,
        autoload_model=False,
        store_raw_text=False,
        multilingual_bridge_enabled=False,
        database_url=None,
    )
    app = create_app(settings=settings, predictor=_StubPredictor())
    app.state.db = _FakeDb()

    client = TestClient(app)
    resp = client.post(
        "/api/voice/turn",
        json={
            "transcript": "My card was lost today",
            "src_lang": "eng_Latn",
            "persist_ticket": True,
            "tone": "support",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticket_id"] == "TKT-CUST-9001"
    assert "%" not in body["model_response"]
    assert "lost_or_stolen_card" not in body["model_response"]
    assert captured["store_raw_text"] is False
    assert captured["source"] == "live_triage"


def test_voice_turn_enqueues_live_customer_queue_and_processes_without_raw_text() -> None:
    settings = BackendSettings(
        repo_root=ROOT_DIR,
        configs_dir=ROOT_DIR / "configs",
        checkpoints_dir=ROOT_DIR / "checkpoints",
        data_dir=ROOT_DIR / "data",
        offline_mode=True,
        autoload_model=False,
        store_raw_text=False,
        multilingual_bridge_enabled=False,
        database_url=None,
    )
    app = create_app(settings=settings, predictor=_StubPredictor())
    client = TestClient(app)

    raw_secret_text = "My secret debit card number is missing"
    turn_resp = client.post(
        "/api/voice/turn",
        json={
            "transcript": raw_secret_text,
            "src_lang": "eng_Latn",
            "persist_ticket": True,
            "tone": "support",
            "source": "customer",
        },
    )
    assert turn_resp.status_code == 200
    ticket_id = turn_resp.json()["ticket_id"]
    assert ticket_id and ticket_id.startswith("LIVE-")

    q_resp = client.get("/api/voice/queue")
    assert q_resp.status_code == 200
    q_body = q_resp.json()
    assert q_body["pending_count"] == 1
    assert len(q_body["items"]) == 1
    item = q_body["items"][0]
    assert item["ticket_id"] == ticket_id
    assert item["predicted_intent"] == "lost_or_stolen_card"
    assert item["status"] == "pending"
    assert raw_secret_text not in str(item)

    proc_resp = client.post(f"/api/voice/queue/{ticket_id}/process")
    assert proc_resp.status_code == 200
    proc_body = proc_resp.json()
    assert proc_body["item"]["status"] == "processed"
    assert proc_body["pending_count"] == 0

    schema_paths = [
        p for p in app.openapi().get("paths", {}) if p.startswith("/api/v1/")
    ]
    assert len(schema_paths) == 13

