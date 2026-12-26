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
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from backend.services.multilingual_bridge import infer_devanagari_src_lang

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


class VoiceTurnRequest(BaseModel):
    """Payload for the ASR -> IndicTrans2 -> Gritzo model routing voice turn."""

    transcript: str = Field(..., min_length=1, max_length=2000)
    src_lang: Literal["hin_Deva", "mar_Deva", "eng_Latn"] | None = None
    persist_ticket: bool = False
    tone: Literal["concise", "operational", "support"] = "concise"


def _build_voice_model_reply(prediction: dict[str, object]) -> str:
    """Build a concise, grounded 3-part spoken reply for Gritzo voice turns."""
    raw_intent = str(prediction.get("predicted_intent") or "").replace("_", " ").strip()
    team = str(prediction.get("support_team") or "support").replace("_", " ").strip()
    conf = float(prediction.get("calibrated_confidence") or 0.0) * 100.0
    margin = float(prediction.get("top1_top2_margin") or 0.0) * 100.0
    signals = prediction.get("uncertainty_signals")
    energy = (
        float(signals.get("energy", 0.0)) if isinstance(signals, dict) else 0.0
    )
    action = str(prediction.get("action") or "human_escalate")

    if action == "auto_handle":
        return (
            f"Understood — this looks like {raw_intent}. "
            f"At {conf:.1f}% confidence with a {margin:.1f}% margin, I've auto-routed it to {team}."
        )
    if action == "clarify_with_top_k":
        return (
            f"Got it — I'm hearing {raw_intent}. "
            f"At {conf:.1f}% confidence, I've paused to ask for clarification before routing."
        )
    if action == "suspected_oos_review":
        return (
            f"I heard your message, closest banking match {raw_intent}. "
            f"Due to low confidence ({conf:.1f}%) and high energy ({energy:.2f}), "
            "I've routed it to manual review."
        )
    if conf < 25.0:
        return (
            f"I heard your message, but confidence is only {conf:.1f}%. "
            "Because that's too low to route reliably, I've escalated it for human review."
        )
    return (
        f"I heard your request, closest match {raw_intent}. "
        f"Because confidence is only {conf:.1f}%, I've escalated it to {team} for human review."
    )


@router.post("/turn", include_in_schema=False)
async def voice_turn(payload: VoiceTurnRequest, request: Request) -> Response:
    """Process ASR transcript -> optional IndicTrans2 -> Gritzo routing -> spoken reply.

    Mounted under ``/api/voice`` with ``include_in_schema=False`` so the 13
    ``/api/v1`` OpenAPI routes stay untouched. Honours ``store_raw_text=false``
    by never persisting raw transcripts or translations to disk/DB.
    """
    inference = getattr(request.app.state, "inference", None)
    if inference is None or not inference.is_loaded:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "model_not_ready",
                    "message": "Gritzo inference model is not loaded yet.",
                }
            },
        )

    cleaned_transcript = payload.transcript.strip()
    if not cleaned_transcript:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "empty_transcript",
                    "message": "Transcript cannot be empty.",
                }
            },
        )

    resolved_src = payload.src_lang or infer_devanagari_src_lang(cleaned_transcript)
    outcome, prediction = await inference.predict_voice_turn(
        cleaned_transcript,
        src_lang=resolved_src,
    )
    translated_english = outcome.inference_text if outcome.bridge_active else None
    bridge_status: Literal["ok", "fallback_raw", "degraded_offline"] = (
        "ok"
        if outcome.bridge_active
        else "degraded_offline"
        if outcome.translation_failed
        else "fallback_raw"
    )
    model_response = _build_voice_model_reply(prediction)

    return JSONResponse(
        status_code=200,
        content={
            "input_transcript": cleaned_transcript,
            "translated_english": translated_english,
            "bridge_status": bridge_status,
            "bridge_active": outcome.bridge_active,
            "translated_from_script": outcome.translated_from_script,
            "src_lang": resolved_src,
            "model_response": model_response,
            "routing_decision": prediction,
        },
        headers={"Cache-Control": "no-store"},
    )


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
