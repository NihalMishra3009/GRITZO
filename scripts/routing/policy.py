"""Deterministic, threshold-based intelligent routing policy engine.

Implements the simplest effective strategy recommended by Phase 5B:
- Primary score: calibrated top-1 probability (``msp``) and top-1 vs top-2
  probability ``margin`` (parameter-free; no learned LR combiner).
- Secondary OOS guardrail: free-energy score ``-T * logsumexp(z / T)``
  calibrated strictly on in-distribution validation quantiles.

Note on scope:
Softmax uncertainty does NOT reliably detect multi-intent or cleanly phrased
under-specified queries (measured in Phase 5B.2). Non-auto tiers return Top-k
candidate suggestions and explicit human-review paths rather than claiming
automated multi-intent detection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from calibration import softmax_with_temperature
from uncertainty import (
    calibrated_max_prob,
    energy_score,
    normalized_entropy,
    top1_top2_margin,
)

LIMITATION_NOTE = (
    "Single-label routing uncertainty does not guarantee detection of "
    "multi-intent or cleanly phrased ambiguous queries."
)


class RoutingAction(StrEnum):
    """Supported downstream routing outcomes."""

    AUTO_HANDLE = "auto_handle"
    CLARIFY_WITH_TOP_K = "clarify_with_top_k"
    HUMAN_ESCALATE = "human_escalate"
    OUT_OF_SCOPE_REJECT = "out_of_scope_reject"


@dataclass(frozen=True)
class RoutingPolicyConfig:
    """Versioned, JSON-serializable routing thresholds and metadata."""

    temperature: float
    oos_energy_threshold: float
    auto_min_msp: float
    auto_min_margin: float
    clarify_min_msp: float
    clarify_min_margin: float
    top_k: int = 3
    selected_model: str = "EXP-005"
    calibration_ref: str = "CAL-001"
    policy_id: str = "ROUTE-001"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        for name in (
            "auto_min_msp",
            "auto_min_margin",
            "clarify_min_msp",
            "clarify_min_margin",
        ):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        if self.auto_min_msp < self.clarify_min_msp:
            raise ValueError("auto_min_msp must be >= clarify_min_msp.")
        if self.auto_min_margin < self.clarify_min_margin:
            raise ValueError("auto_min_margin must be >= clarify_min_margin.")
        if not np.isfinite(self.oos_energy_threshold):
            raise ValueError("oos_energy_threshold must be finite.")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RoutingPolicyConfig:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(**payload)


@dataclass(frozen=True)
class RoutingDecision:
    """Structured routing output for a single query."""

    action: RoutingAction
    reason_code: str
    predicted_intent: str
    calibrated_confidence: float
    top1_top2_margin: float
    normalized_entropy: float
    energy: float
    top_k_candidates: tuple[dict[str, Any], ...]
    requires_human_review: bool
    limitation_note: str = LIMITATION_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "reason_code": self.reason_code,
            "predicted_intent": self.predicted_intent,
            "calibrated_confidence": round(self.calibrated_confidence, 4),
            "top1_top2_margin": round(self.top1_top2_margin, 4),
            "normalized_entropy": round(self.normalized_entropy, 4),
            "energy": round(self.energy, 4),
            "top_k_candidates": list(self.top_k_candidates),
            "requires_human_review": self.requires_human_review,
            "limitation_note": self.limitation_note,
        }


def route_from_signals(
    *,
    predicted_intent: str,
    calibrated_confidence: float,
    margin: float,
    norm_entropy: float,
    energy: float,
    top_k_candidates: tuple[dict[str, Any], ...],
    config: RoutingPolicyConfig,
) -> RoutingDecision:
    """Apply deterministic routing rules to precomputed calibrated signals.

    Priority order:
    1. OOS energy guardrail (checked first so high-energy domain-adjacent OOS
       inputs are caught even when softmax probability is sharply peaked).
    2. Auto-handle when both calibrated confidence and margin meet strict bars.
    3. Clarify-with-top-k when signals meet the moderate bar.
    4. Human escalation otherwise.
    """
    if energy >= config.oos_energy_threshold:
        action = RoutingAction.OUT_OF_SCOPE_REJECT
        reason = "high_energy_oos_guardrail"
        needs_human = True
    elif calibrated_confidence >= config.auto_min_msp and margin >= config.auto_min_margin:
        action = RoutingAction.AUTO_HANDLE
        reason = "high_confidence_clear_margin"
        needs_human = False
    elif calibrated_confidence >= config.clarify_min_msp and margin >= config.clarify_min_margin:
        action = RoutingAction.CLARIFY_WITH_TOP_K
        if calibrated_confidence >= config.auto_min_msp:
            reason = "close_top2_margin"
        elif margin >= config.auto_min_margin:
            reason = "moderate_confidence"
        else:
            reason = "moderate_confidence_and_margin"
        needs_human = False
    else:
        action = RoutingAction.HUMAN_ESCALATE
        if calibrated_confidence < config.clarify_min_msp and margin < config.clarify_min_margin:
            reason = "low_confidence_and_margin"
        elif calibrated_confidence < config.clarify_min_msp:
            reason = "low_confidence_escalate"
        else:
            reason = "very_close_margin_escalate"
        needs_human = True

    return RoutingDecision(
        action=action,
        reason_code=reason,
        predicted_intent=predicted_intent,
        calibrated_confidence=float(calibrated_confidence),
        top1_top2_margin=float(margin),
        normalized_entropy=float(norm_entropy),
        energy=float(energy),
        top_k_candidates=top_k_candidates,
        requires_human_review=needs_human,
    )


def route_batch(
    logits: np.ndarray,
    id2label: dict[int, str],
    config: RoutingPolicyConfig,
) -> list[RoutingDecision]:
    """Calibrate logits and route every row using shared uncertainty helpers."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(id2label):
        raise ValueError(
            f"logits shape {arr.shape} does not match id2label size ({len(id2label)})."
        )
    if arr.shape[0] == 0:
        return []

    probs = softmax_with_temperature(arr, config.temperature)
    msp_vec = calibrated_max_prob(probs)
    margin_vec = top1_top2_margin(probs)
    entropy_vec = normalized_entropy(probs)
    energy_vec = energy_score(arr, temperature=config.temperature)
    k = min(config.top_k, arr.shape[1])

    decisions: list[RoutingDecision] = []
    for i in range(arr.shape[0]):
        top_idx = np.argsort(-probs[i])[:k]
        candidates = tuple(
            {"intent": id2label[int(idx)], "probability": round(float(probs[i, idx]), 4)}
            for idx in top_idx
        )
        decisions.append(
            route_from_signals(
                predicted_intent=candidates[0]["intent"],
                calibrated_confidence=float(msp_vec[i]),
                margin=float(margin_vec[i]),
                norm_entropy=float(entropy_vec[i]),
                energy=float(energy_vec[i]),
                top_k_candidates=candidates,
                config=config,
            )
        )
    return decisions


def route_single(
    logits_1d: np.ndarray,
    id2label: dict[int, str],
    config: RoutingPolicyConfig,
) -> RoutingDecision:
    """Route a single 1D logit vector."""
    arr = np.asarray(logits_1d, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D logits vector, got shape {arr.shape}.")
    return route_batch(arr[np.newaxis, :], id2label, config)[0]


def evaluate_routing_decisions(
    decisions: list[RoutingDecision],
    y_true_intents: list[str],
) -> dict[str, Any]:
    """Compute exact per-tier coverage, accuracy, and error-catch metrics."""
    n = len(decisions)
    if n == 0 or n != len(y_true_intents):
        raise ValueError("decisions and y_true_intents must be non-empty and equal length.")

    actions = [d.action for d in decisions]
    correct = np.array(
        [d.predicted_intent == y for d, y in zip(decisions, y_true_intents, strict=True)],
        dtype=bool,
    )
    total_errors = int((~correct).sum())

    tier_breakdown: dict[str, dict[str, Any]] = {}
    for act in RoutingAction:
        mask = np.array([a == act for a in actions], dtype=bool)
        count = int(mask.sum())
        tier_acc = round(float(correct[mask].mean()), 4) if count > 0 else None
        tier_err = int((~correct[mask]).sum()) if count > 0 else 0
        tier_breakdown[act.value] = {
            "count": count,
            "share": round(count / n, 4),
            "accuracy": tier_acc,
            "errors": tier_err,
        }

    auto_mask = np.array([a == RoutingAction.AUTO_HANDLE for a in actions], dtype=bool)
    non_auto_mask = ~auto_mask
    auto_count = int(auto_mask.sum())
    caught_errors = int((~correct[non_auto_mask]).sum())
    auto_top3_hits = 0
    clarify_top3_hits = 0
    for d, y in zip(decisions, y_true_intents, strict=True):
        top_names = {c["intent"] for c in d.top_k_candidates}
        if y in top_names:
            if d.action == RoutingAction.AUTO_HANDLE:
                auto_top3_hits += 1
            elif d.action == RoutingAction.CLARIFY_WITH_TOP_K:
                clarify_top3_hits += 1

    clarify_count = tier_breakdown[RoutingAction.CLARIFY_WITH_TOP_K.value]["count"]
    return {
        "total_samples": n,
        "overall_accuracy": round(float(correct.mean()), 4),
        "total_errors": total_errors,
        "auto_coverage": round(auto_count / n, 4),
        "auto_accuracy": round(float(correct[auto_mask].mean()), 4) if auto_count > 0 else None,
        "auto_errors": int((~correct[auto_mask]).sum()),
        "error_interception_rate": (
            round(caught_errors / total_errors, 4) if total_errors > 0 else None
        ),
        "clarify_top_k_recall": (
            round(clarify_top3_hits / clarify_count, 4) if clarify_count > 0 else None
        ),
        "auto_top_k_recall": (round(auto_top3_hits / auto_count, 4) if auto_count > 0 else None),
        "id_oos_false_reject_rate": tier_breakdown[RoutingAction.OUT_OF_SCOPE_REJECT.value][
            "share"
        ],
        "tiers": tier_breakdown,
    }
