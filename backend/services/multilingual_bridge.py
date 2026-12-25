"""Opt-in v1.5 Devanagari (Hindi/Marathi) -> English bridge for IntentFit.

Disabled by default (``INTENTFIT_MULTILINGUAL_BRIDGE_ENABLED=false``).
Triggers strictly on Devanagari Unicode script (``\\u0900``-``\\u097F``) and
explicitly excludes English and Romanized Hinglish. Never logs or persists
raw Devanagari or intermediate translated English text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from routing import RoutingPolicyConfig

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")

# Conservative extra confidence/margin buffer applied to translated inputs so
# borderline MT outputs fall back to clarification/human escalation.
TRANSLATED_BORDERLINE_BUFFER = 0.03
TRANSLATED_MSP_CAP = 0.985
TRANSLATED_MARGIN_CAP = 0.96

TranslatedScriptLiteral = Literal["devanagari"]


class TranslationUnavailableError(RuntimeError):
    """Raised when no offline Devanagari translator backend is available."""


class TranslatorProtocol(Protocol):
    """Minimal offline translator interface (zero external network calls)."""

    def translate_to_english(self, text: str) -> str: ...


class OfflineUnavailableTranslator:
    """Default offline placeholder adapter when no local MT weights are loaded."""

    def translate_to_english(self, text: str) -> str:
        del text
        raise TranslationUnavailableError(
            "No local offline Devanagari translator is configured."
        )


def detect_devanagari_script(text: str) -> bool:
    """Return True strictly for Devanagari-dominant input (Hindi/Marathi).

    Excludes English and Romanized Hinglish (Latin script).
    """
    if not text:
        return False
    devanagari_count = len(DEVANAGARI_RE.findall(text))
    if devanagari_count < 2:
        return False
    ascii_alpha_count = len(ASCII_ALPHA_RE.findall(text))
    total_alpha = devanagari_count + ascii_alpha_count
    if total_alpha == 0:
        return False
    return (devanagari_count / total_alpha) >= 0.5


@dataclass(frozen=True)
class BridgeOutcome:
    """Structured translation metadata without retaining raw text in DB/logs."""

    inference_text: str
    bridge_active: bool
    translated_from_script: TranslatedScriptLiteral | None
    translation_failed: bool


class DevanagariBridge:
    """Disabled-by-default, script-gated Devanagari translation wrapper."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        translator: TranslatorProtocol | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._translator: TranslatorProtocol = translator or OfflineUnavailableTranslator()

    def prepare(self, text: str) -> BridgeOutcome:
        """Optionally translate Devanagari text; pass English/Hinglish untouched."""
        if not self.enabled or not detect_devanagari_script(text):
            return BridgeOutcome(
                inference_text=text,
                bridge_active=False,
                translated_from_script=None,
                translation_failed=False,
            )

        try:
            translated = self._translator.translate_to_english(text)
        except Exception as exc:
            logger.warning(
                "Offline Devanagari translation unavailable (%s); escalating safely.",
                type(exc).__name__,
            )
            return BridgeOutcome(
                inference_text=text,
                bridge_active=False,
                translated_from_script=None,
                translation_failed=True,
            )

        cleaned = (translated or "").strip()
        if not cleaned:
            return BridgeOutcome(
                inference_text=text,
                bridge_active=False,
                translated_from_script=None,
                translation_failed=True,
            )

        return BridgeOutcome(
            inference_text=cleaned,
            bridge_active=True,
            translated_from_script="devanagari",
            translation_failed=False,
        )


def apply_bridge_guardrail(
    prediction: dict[str, Any],
    outcome: BridgeOutcome,
    policy: RoutingPolicyConfig,
) -> dict[str, Any]:
    """Attach bridge flags and apply conservative escalation on translated inputs.

    Never embeds raw Devanagari or translated English text into explanations.
    """
    prediction["bridge_active"] = outcome.bridge_active
    prediction["translated_from_script"] = outcome.translated_from_script

    action = str(prediction.get("action", "human_escalate"))

    if outcome.translation_failed:
        if action != "suspected_oos_review":
            prediction["action"] = "human_escalate"
            prediction["requires_human_review"] = True
            prediction["reason_code"] = "multilingual_translation_unavailable"
            prediction["explanation"] = (
                "Offline Devanagari (HI/MR -> EN) translation is unavailable; "
                "escalated for human review without auto-executing a banking action."
            )
        return prediction

    if not outcome.bridge_active or action != "auto_handle":
        return prediction

    risk_tier = str(prediction.get("risk_tier", "low"))
    conf = float(prediction.get("calibrated_confidence", 0.0))
    margin = float(prediction.get("top1_top2_margin", 0.0))

    base_msp = float(policy.auto_min_msp)
    base_margin = float(policy.auto_min_margin)
    if risk_tier == "high":
        if policy.high_risk_auto_min_msp is not None:
            base_msp = max(base_msp, float(policy.high_risk_auto_min_msp))
        if policy.high_risk_auto_min_margin is not None:
            base_margin = max(base_margin, float(policy.high_risk_auto_min_margin))

    req_msp = min(base_msp + TRANSLATED_BORDERLINE_BUFFER, TRANSLATED_MSP_CAP)
    req_margin = min(base_margin + TRANSLATED_BORDERLINE_BUFFER, TRANSLATED_MARGIN_CAP)

    if conf < req_msp or margin < req_margin:
        prediction["requires_human_review"] = True
        if risk_tier == "high":
            prediction["action"] = "human_escalate"
            prediction["reason_code"] = "translated_borderline_high_risk_escalate"
            prediction["explanation"] = (
                f"Translated (HI/MR -> EN) high-risk input scored borderline "
                f"(confidence {conf * 100:.1f}% vs {req_msp * 100:.1f}%, "
                f"margin {margin * 100:.1f}% vs {req_margin * 100:.1f}%); "
                "escalated for human review."
            )
        else:
            prediction["action"] = "clarify_with_top_k"
            prediction["reason_code"] = "translated_borderline_clarify"
            prediction["explanation"] = (
                f"Translated (HI/MR -> EN) input scored borderline "
                f"(confidence {conf * 100:.1f}% vs {req_msp * 100:.1f}%, "
                f"margin {margin * 100:.1f}% vs {req_margin * 100:.1f}%); "
                "paused for clarification before routing."
            )

    return prediction
