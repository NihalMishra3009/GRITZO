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

INDICTRANS2_MODEL_ID = "ai4bharat/indictrans2-indic-en-dist-200M"
MARATHI_MARKER_RE = re.compile(r"[\u0933\u0934]|माझ[ंाेी]|तुम्ही|आहे|नाही|मला")

TranslatedScriptLiteral = Literal["devanagari"]
IndicTransSrcLang = Literal["hin_Deva", "mar_Deva", "eng_Latn"]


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


def infer_devanagari_src_lang(text: str) -> IndicTransSrcLang:
    """Infer IndicTrans2 source tag (hin_Deva / mar_Deva / eng_Latn)."""
    if not detect_devanagari_script(text):
        return "eng_Latn"
    if MARATHI_MARKER_RE.search(text):
        return "mar_Deva"
    return "hin_Deva"


class _FallbackIndicProcessor:
    """Pure-Python fallback when IndicTransToolkit Cython build tools are unavailable."""

    def preprocess_batch(
        self,
        sentences: list[str],
        *,
        src_lang: str,
        tgt_lang: str,
    ) -> list[str]:
        return [f"{src_lang} {tgt_lang} {' '.join(s.split())}" for s in sentences]

    def postprocess_batch(self, sentences: list[str], *, lang: str) -> list[str]:
        del lang
        return [" ".join(s.split()) for s in sentences]


class IndicTrans2Translator:
    """Lazy-loaded offline adapter for ``ai4bharat/indictrans2-indic-en-dist-200M``."""

    def __init__(
        self,
        *,
        model_id: str = INDICTRANS2_MODEL_ID,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.local_files_only = local_files_only
        self._tokenizer: Any = None
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None and self._processor is not None:
            return
        try:
            import sys
            import types

            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            if "transformers.onnx" not in sys.modules:
                try:
                    import transformers.onnx  # type: ignore[import-not-found]  # noqa: F401
                except ModuleNotFoundError:
                    onnx_stub = types.ModuleType("transformers.onnx")
                    onnx_stub.__path__ = []
                    onnx_stub.OnnxConfig = type("OnnxConfig", (), {})  # type: ignore[attr-defined]
                    onnx_stub.OnnxSeq2SeqConfigWithPast = type(  # type: ignore[attr-defined]
                        "OnnxSeq2SeqConfigWithPast", (), {}
                    )
                    onnx_utils_stub = types.ModuleType("transformers.onnx.utils")
                    onnx_utils_stub.compute_effective_axis_dimension = (  # type: ignore[attr-defined]
                        lambda *args, **kwargs: 0
                    )
                    onnx_stub.utils = onnx_utils_stub  # type: ignore[attr-defined]
                    sys.modules["transformers.onnx"] = onnx_stub
                    sys.modules["transformers.onnx.utils"] = onnx_utils_stub
        except Exception as exc:
            raise TranslationUnavailableError(
                f"IndicTrans2 dependencies unavailable ({type(exc).__name__})."
            ) from exc

        try:
            from IndicTransToolkit import IndicProcessor  # type: ignore[import-not-found]

            processor: Any = IndicProcessor(inference=True)
        except Exception:
            processor = _FallbackIndicProcessor()

        try:
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase

            orig_new = PreTrainedTokenizerBase.__new__

            def _compat_new(cls: type, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                inst = orig_new(cls)
                inst.__dict__.setdefault("_special_tokens_map", {})
                inst.__dict__.setdefault("verbose", False)
                return inst

            PreTrainedTokenizerBase.__new__ = staticmethod(_compat_new)  # type: ignore[assignment]
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                    local_files_only=self.local_files_only,
                )
            finally:
                PreTrainedTokenizerBase.__new__ = orig_new  # type: ignore[assignment]
            from transformers import AutoConfig
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cfg = AutoConfig.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                local_files_only=self.local_files_only,
            )
            auto_map = getattr(cfg, "auto_map", {}) or {}
            seq2seq_ref = auto_map.get("AutoModelForSeq2SeqLM")
            if isinstance(seq2seq_ref, str):
                model_cls = get_class_from_dynamic_module(
                    seq2seq_ref,
                    self.model_id,
                    local_files_only=self.local_files_only,
                )
                orig_tie = getattr(model_cls, "tie_weights", None)
                if callable(orig_tie) and not getattr(orig_tie, "_gritzo_compat", False):
                    def _compat_tie(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        del args, kwargs
                        return orig_tie(inst)

                    _compat_tie._gritzo_compat = True  # type: ignore[attr-defined]
                    model_cls.tie_weights = _compat_tie  # type: ignore[method-assign]
                if not hasattr(model_cls, "_tie_or_clone_weights"):
                    def _compat_tie_or_clone(inst: Any, out_emb: Any, in_emb: Any) -> None:
                        del inst
                        out_emb.weight = in_emb.weight

                    model_cls._tie_or_clone_weights = _compat_tie_or_clone  # type: ignore[attr-defined]

            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                local_files_only=self.local_files_only,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            if torch.cuda.is_available():
                self._model = self._model.to("cuda")
            self._model.eval()
            self._processor = processor
        except Exception as exc:
            raise TranslationUnavailableError(
                f"Failed to load {self.model_id} offline ({type(exc).__name__})."
            ) from exc

    def translate_to_english(self, text: str, src_lang: str | None = None) -> str:
        """Translate Devanagari Hindi/Marathi text to English via IndicTrans2."""
        resolved_src = src_lang or infer_devanagari_src_lang(text)
        if resolved_src == "eng_Latn":
            return text
        self._ensure_loaded()
        import torch

        batch = self._processor.preprocess_batch(
            [text],
            src_lang=resolved_src,
            tgt_lang="eng_Latn",
        )
        inputs = self._tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
        )
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=3,
                num_return_sequences=1,
            )
        self._tokenizer._switch_to_target_mode()
        try:
            decoded = self._tokenizer.batch_decode(
                generated.detach().cpu().tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        finally:
            self._tokenizer._switch_to_input_mode()
        post = self._processor.postprocess_batch(decoded, lang="eng_Latn")
        return (post[0] if post else "").strip()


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

    def prepare(self, text: str, src_lang: str | None = None) -> BridgeOutcome:
        """Optionally translate Devanagari text; pass English/Hinglish untouched."""
        if not self.enabled or not detect_devanagari_script(text):
            return BridgeOutcome(
                inference_text=text,
                bridge_active=False,
                translated_from_script=None,
                translation_failed=False,
            )

        try:
            if src_lang and isinstance(self._translator, IndicTrans2Translator):
                translated = self._translator.translate_to_english(text, src_lang=src_lang)
            else:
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
