"""Optional server-side ElevenLabs TTS route for the Live Triage voice agent.

Mounted under ``/api/voice`` with ``include_in_schema=False`` so the frozen
13-route ``/api/v1`` OpenAPI contract remains unchanged. Never exposes API keys
or logs raw customer text.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Literal

import anyio
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

router = APIRouter(tags=["voice"])

DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel — clear female voice
DEFAULT_MODEL_ID = "eleven_turbo_v2_5"
SUPPORTED_TONES: tuple[str, ...] = ("concise", "operational", "support")

_DEFAULT_VOICE_SETTINGS: dict[str, float | bool] = {
    "stability": 0.7,
    "similarity_boost": 0.75,
    "style": 0.0,
    "use_speaker_boost": False,
    "speed": 1.0,
}

_TONE_VOICE_SETTINGS: dict[str, dict[str, float | bool]] = {
    "concise": dict(_DEFAULT_VOICE_SETTINGS),
    "operational": dict(_DEFAULT_VOICE_SETTINGS),
    "support": dict(_DEFAULT_VOICE_SETTINGS),
}


class VoiceTtsRequest(BaseModel):
    """Payload for grounded spoken reply synthesis."""

    text: str = Field(..., min_length=1, max_length=900)
    tone: Literal["concise", "operational", "support"] = "concise"
    voice_id: str | None = Field(default=None, max_length=80)


def _get_elevenlabs_config() -> tuple[str | None, str, str]:
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip() or None
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or DEFAULT_VOICE_ID
    model_id = os.environ.get("ELEVENLABS_MODEL_ID", "").strip() or DEFAULT_MODEL_ID
    return api_key, voice_id, model_id


def _synthesize_elevenlabs(
    *,
    api_key: str,
    voice_id: str,
    model_id: str,
    text: str,
    tone: str,
) -> bytes:
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    body = json.dumps(
        {
            "text": text,
            "model_id": model_id,
            "voice_settings": _TONE_VOICE_SETTINGS.get(tone, _TONE_VOICE_SETTINGS["concise"]),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "xi-api-key": api_key,
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return resp.read()


@router.get("/status", include_in_schema=False)
async def voice_status() -> dict[str, object]:
    """Report server-side ElevenLabs configuration state without exposing keys."""
    api_key, voice_id, model_id = _get_elevenlabs_config()
    return {
        "elevenlabs_configured": bool(api_key),
        "default_voice_id": voice_id,
        "model_id": model_id,
        "tones": list(SUPPORTED_TONES),
    }


@router.post("/tts", include_in_schema=False)
async def voice_tts(payload: VoiceTtsRequest) -> Response:
    """Synthesize a grounded triage reply via ElevenLabs with safe 503 fallback."""
    api_key, default_voice_id, model_id = _get_elevenlabs_config()
    if not api_key:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "elevenlabs_not_configured",
                    "message": (
                        "ElevenLabs TTS is not configured on this server; "
                        "falling back to silent text."
                    ),
                }
            },
        )

    resolved_voice_id = (payload.voice_id or "").strip() or default_voice_id
    try:
        audio_bytes = await anyio.to_thread.run_sync(
            lambda: _synthesize_elevenlabs(
                api_key=api_key,
                voice_id=resolved_voice_id,
                model_id=model_id,
                text=payload.text.strip(),
                tone=payload.tone,
            )
        )
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "elevenlabs_unavailable",
                    "message": (
                        "ElevenLabs synthesis unavailable or quota reached; "
                        "falling back to silent text."
                    ),
                }
            },
        )

    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )
