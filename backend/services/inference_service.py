"""Thread-safe singleton wrapper around ``scripts.inference.IntentFitPredictor``.

Loads ``EXP-005`` weights once on FastAPI startup and serializes GPU/CPU
forward passes behind a single lock without duplicating any ML or routing logic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import anyio

from backend.services.multilingual_bridge import (
    BridgeOutcome,
    DevanagariBridge,
    IndicTrans2Translator,
    TranslatorProtocol,
    apply_bridge_guardrail,
)
from backend.settings import (
    BackendSettings,
    compute_effective_high_risk_thresholds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inference import DEFAULT_EXP_NAME, IntentFitPredictor  # noqa: E402
from routing import RoutingPolicyConfig  # noqa: E402

logger = logging.getLogger(__name__)


class PredictorProtocol(Protocol):
    """Minimal interface fulfilled by ``IntentFitPredictor`` and test doubles."""

    policy: RoutingPolicyConfig
    device: Any

    def predict(self, text: str) -> dict[str, Any]: ...
    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]: ...


class InferenceService:
    """Manages singleton predictor lifecycle, locking, and hot policy swaps."""

    def __init__(
        self,
        settings: BackendSettings,
        *,
        predictor: PredictorProtocol | None = None,
        translator: TranslatorProtocol | None = None,
    ) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._predictor: PredictorProtocol | None = predictor
        self._bridge = DevanagariBridge(
            enabled=settings.multilingual_bridge_enabled,
            translator=translator or IndicTrans2Translator(local_files_only=settings.offline_mode),
        )
        self._active_mode: str = settings.default_policy_mode
        self._high_risk_enabled: bool = False
        self._startup_error: str | None = None
        self._profile_model_id: str | None = None
        self._profile_calibration_ref: str | None = None
        self._profile_temperature: float | None = None

    def _resolve_profile(self) -> tuple[Path, str | None, str | None, float | None]:
        """Resolve active checkpoint directory and SHA-256-verified calibration override."""
        if self.settings.model_profile == "oe_cf_001":
            ckpt_dir = self.settings.checkpoints_dir / "sujal_candidate" / "oe_cf_001" / "best"
            weights_file = ckpt_dir / "model.safetensors"
            cal_path = self.settings.configs_dir / "calibration_oe_cf_001.json"
            if not weights_file.exists():
                raise FileNotFoundError(f"OE-CF-001 weights not found: {weights_file}")
            if not cal_path.exists():
                raise FileNotFoundError(f"OE-CF-001 calibration file not found: {cal_path}")
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            expected_sha = str(cal.get("checkpoint_sha256", "")).strip().lower()
            if expected_sha:
                h = hashlib.sha256()
                with weights_file.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        h.update(chunk)
                actual_sha = h.hexdigest().lower()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"OE-CF-001 checkpoint SHA-256 mismatch: "
                        f"expected={expected_sha}, actual={actual_sha}"
                    )
            return (
                ckpt_dir,
                str(cal.get("model_id", "OE-CF-001")),
                str(cal.get("calibration_id", "CAL-OE-CF-001")),
                float(cal["temperature_final"]),
            )
        return (self.settings.checkpoints_dir / DEFAULT_EXP_NAME / "best", None, None, None)

    def _apply_profile_to_policy(self, policy: RoutingPolicyConfig) -> RoutingPolicyConfig:
        """Apply profile metadata and temperature without altering policy thresholds."""
        if (
            self._profile_model_id is None
            or self._profile_calibration_ref is None
            or self._profile_temperature is None
        ):
            return policy
        return RoutingPolicyConfig(
            **{
                **asdict(policy),
                "selected_model": self._profile_model_id,
                "calibration_ref": self._profile_calibration_ref,
                "temperature": self._profile_temperature,
            }
        )

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    @property
    def startup_error(self) -> str | None:
        return self._startup_error

    @property
    def active_mode(self) -> str:
        return self._active_mode

    @property
    def high_risk_enabled(self) -> bool:
        return self._high_risk_enabled

    def load(self) -> None:
        """Instantiate the offline ``IntentFitPredictor`` once during startup."""
        with self._lock:
            if self._predictor is not None:
                return
            try:
                ckpt_dir, model_id, cal_ref, temp = self._resolve_profile()
                policy_path = self.settings.policy_path_for_mode(self._active_mode)
                team_map_path = self.settings.configs_dir / "support_team_map.json"
                label_map_path = self.settings.data_dir / "splits" / "label_map.json"

                self._profile_model_id = model_id
                self._profile_calibration_ref = cal_ref
                self._profile_temperature = temp
                predictor = IntentFitPredictor(
                    checkpoint_dir=ckpt_dir,
                    policy_path=policy_path,
                    team_map_path=team_map_path,
                    label_map_path=label_map_path,
                    device=self.settings.inference_device,
                )
                predictor.policy = self._apply_profile_to_policy(predictor.policy)
                self._predictor = predictor
                self._startup_error = None
                logger.info(
                    "Loaded IntentFitPredictor offline profile=%s model=%s cal=%s "
                    "device=%s policy=%s",
                    self.settings.model_profile,
                    self._predictor.policy.selected_model,
                    self._predictor.policy.calibration_ref,
                    self._predictor.device,
                    self._predictor.policy.policy_id,
                )
            except Exception as exc:
                self._startup_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed to initialize IntentFitPredictor.")

    def _ensure_loaded(self) -> PredictorProtocol:
        if self._predictor is None:
            raise RuntimeError(self._startup_error or "Inference model is not loaded.")
        return self._predictor

    def effective_thresholds_snapshot(self) -> dict[str, Any]:
        """Return effective routing thresholds for persistence alongside predictions."""
        with self._lock:
            pred = self._ensure_loaded()
            pol = pred.policy
            return {
                "policy_id": pol.policy_id,
                "mode": self._active_mode,
                "high_risk_protection_enabled": self._high_risk_enabled,
                "temperature": pol.temperature,
                "oos_energy_threshold": pol.oos_energy_threshold,
                "auto_min_msp": pol.auto_min_msp,
                "auto_min_margin": pol.auto_min_margin,
                "clarify_min_msp": pol.clarify_min_msp,
                "clarify_min_margin": pol.clarify_min_margin,
                "high_risk_auto_min_msp": pol.high_risk_auto_min_msp,
                "high_risk_auto_min_margin": pol.high_risk_auto_min_margin,
            }

    def health_snapshot(self) -> dict[str, Any]:
        """Return non-blocking status metadata without printing customer text."""
        with self._lock:
            pred = self._predictor
            return {
                "status": "ok" if pred is not None else "degraded",
                "model_loaded": pred is not None,
                "model_id": pred.policy.selected_model if pred is not None else None,
                "calibration_ref": pred.policy.calibration_ref if pred is not None else None,
                "device": str(pred.device) if pred is not None else None,
                "offline_mode": self.settings.offline_mode,
                "active_policy_mode": self._active_mode if pred is not None else None,
                "active_policy_id": pred.policy.policy_id if pred is not None else None,
                "high_risk_protection_enabled": self._high_risk_enabled,
                "store_raw_text": self.settings.store_raw_text,
                "startup_error": self._startup_error,
            }

    def apply_policy(self, *, mode: str, high_risk_protection_enabled: bool) -> RoutingPolicyConfig:
        """Hot-swap the active routing policy without reloading DistilBERT weights."""
        preset_path = self.settings.policy_path_for_mode(mode)
        preset = RoutingPolicyConfig.load(preset_path)
        hr_msp, hr_margin = compute_effective_high_risk_thresholds(
            preset_auto_min_msp=preset.auto_min_msp,
            preset_auto_min_margin=preset.auto_min_margin,
            enabled=high_risk_protection_enabled,
        )
        updated = self._apply_profile_to_policy(
            RoutingPolicyConfig(
                **{
                    **asdict(preset),
                    "high_risk_auto_min_msp": hr_msp,
                    "high_risk_auto_min_margin": hr_margin,
                }
            )
        )
        with self._lock:
            pred = self._ensure_loaded()
            pred.policy = updated
            self._active_mode = mode
            self._high_risk_enabled = bool(high_risk_protection_enabled)
        return updated

    def _predict_sync(self, text: str) -> dict[str, Any]:
        with self._lock:
            pred = self._ensure_loaded()
            t0 = time.perf_counter()
            outcome = self._bridge.prepare(text)
            result = pred.predict(outcome.inference_text)
            result = apply_bridge_guardrail(result, outcome, pred.policy)
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return result

    def _predict_batch_sync(self, texts: list[str]) -> list[dict[str, Any]]:
        with self._lock:
            pred = self._ensure_loaded()
            return pred.predict_batch(texts)

    async def predict(self, text: str) -> dict[str, Any]:
        """Run serialized single-query inference off the event loop."""
        return await anyio.to_thread.run_sync(self._predict_sync, text)

    def _predict_voice_turn_sync(
        self, text: str, src_lang: str | None = None
    ) -> tuple[BridgeOutcome, dict[str, Any]]:
        with self._lock:
            pred = self._ensure_loaded()
            t0 = time.perf_counter()
            outcome = self._bridge.prepare(text, src_lang=src_lang)
            result = pred.predict(outcome.inference_text)
            result = apply_bridge_guardrail(result, outcome, pred.policy)
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return outcome, result

    async def predict_voice_turn(
        self, text: str, src_lang: str | None = None
    ) -> tuple[BridgeOutcome, dict[str, Any]]:
        """Run serialized voice-turn bridge + inference without altering /api/v1."""
        return await anyio.to_thread.run_sync(self._predict_voice_turn_sync, text, src_lang)

    async def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run serialized batched inference off the event loop."""
        return await anyio.to_thread.run_sync(self._predict_batch_sync, texts)
