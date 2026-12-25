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
