"""Unit tests for the Phase 5C.1 intelligent routing policy engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from routing import (  # noqa: E402
    LIMITATION_NOTE,
    RoutingAction,
    RoutingPolicyConfig,
    evaluate_routing_decisions,
    route_batch,
    route_from_signals,
    route_single,
)


def _sample_config() -> RoutingPolicyConfig:
    return RoutingPolicyConfig(
        policy_id="TEST-ROUTE",
        temperature=1.25,
        oos_energy_threshold=-4.3,
        auto_min_msp=0.85,
        auto_min_margin=0.70,
        clarify_min_msp=0.50,
        clarify_min_margin=0.20,
        top_k=3,
    )


def test_config_validation_and_json_roundtrip(tmp_path: Path) -> None:
    cfg = _sample_config()
    out = tmp_path / "routing.json"
    cfg.save(out)
    assert RoutingPolicyConfig.load(out) == cfg

    with pytest.raises(ValueError, match="temperature"):
        RoutingPolicyConfig(
            temperature=0.0,
            oos_energy_threshold=-4.0,
            auto_min_msp=0.8,
            auto_min_margin=0.6,
            clarify_min_msp=0.5,
            clarify_min_margin=0.2,
        )
    with pytest.raises(ValueError, match="auto_min_msp"):
        RoutingPolicyConfig(
            temperature=1.0,
            oos_energy_threshold=-4.0,
            auto_min_msp=0.4,
            auto_min_margin=0.6,
            clarify_min_msp=0.5,
            clarify_min_margin=0.2,
        )
    with pytest.raises(ValueError, match="top_k"):
        RoutingPolicyConfig(
            temperature=1.0,
            oos_energy_threshold=-4.0,
            auto_min_msp=0.8,
            auto_min_margin=0.6,
            clarify_min_msp=0.5,
            clarify_min_margin=0.2,
            top_k=0,
        )


def test_route_from_signals_all_tiers_and_oos_priority() -> None:
    cfg = _sample_config()
    top_k = (
        {"intent": "card_arrival", "probability": 0.90},
        {"intent": "card_delivery_estimate", "probability": 0.05},
    )

    # 1. OOS guardrail takes priority even when calibrated confidence is very high.
    oos = route_from_signals(
        predicted_intent="beneficiary_not_allowed",
        calibrated_confidence=0.97,
        margin=0.96,
        norm_entropy=0.06,
        energy=-4.3,  # exact boundary (>= triggers OOS)
        top_k_candidates=top_k,
        config=cfg,
    )
    assert oos.action == RoutingAction.OUT_OF_SCOPE_REJECT
    assert oos.reason_code == "high_energy_oos_guardrail"
    assert oos.requires_human_review is True
    assert oos.limitation_note == LIMITATION_NOTE

    # 2. Exact boundary auto-handle.
    auto = route_from_signals(
        predicted_intent="card_arrival",
        calibrated_confidence=0.85,
        margin=0.70,
        norm_entropy=0.10,
        energy=-7.5,
        top_k_candidates=top_k,
        config=cfg,
    )
    assert auto.action == RoutingAction.AUTO_HANDLE
    assert auto.requires_human_review is False

    # 3. Close top-2 margin triggers clarify-with-top-k.
    clarify = route_from_signals(
        predicted_intent="card_arrival",
        calibrated_confidence=0.86,
        margin=0.69,
        norm_entropy=0.18,
        energy=-6.2,
        top_k_candidates=top_k,
        config=cfg,
    )
    assert clarify.action == RoutingAction.CLARIFY_WITH_TOP_K
    assert clarify.reason_code == "close_top2_margin"
    assert clarify.requires_human_review is False

    # 4. Low confidence escalates to human review.
    esc = route_from_signals(
        predicted_intent="card_arrival",
        calibrated_confidence=0.45,
        margin=0.10,
        norm_entropy=0.55,
        energy=-5.1,
        top_k_candidates=top_k,
        config=cfg,
    )
    assert esc.action == RoutingAction.HUMAN_ESCALATE
    assert esc.reason_code == "low_confidence_and_margin"
    assert esc.requires_human_review is True


def test_route_batch_matches_single_and_evaluates_metrics() -> None:
    cfg = RoutingPolicyConfig(
        policy_id="TEST-BATCH",
        temperature=1.0,
        oos_energy_threshold=-2.0,
        auto_min_msp=0.80,
        auto_min_margin=0.60,
        clarify_min_msp=0.45,
        clarify_min_margin=0.15,
        top_k=3,
    )
    id2label = {0: "a", 1: "b", 2: "c", 3: "d"}
    logits = np.array(
        [
            [8.0, 0.0, 0.0, 0.0],  # crisp confident -> auto_handle
            [2.0, 1.5, 0.0, 0.0],  # close top2 -> clarify or escalate
            [0.2, 0.1, 0.0, 0.0],  # flat, high energy -> OOS
        ],
        dtype=np.float64,
    )
    batch = route_batch(logits, id2label, cfg)
    assert len(batch) == 3
    for i, dec in enumerate(batch):
        single = route_single(logits[i], id2label, cfg)
        assert dec == single
        assert len(dec.top_k_candidates) == 3
        probs = [c["probability"] for c in dec.top_k_candidates]
        assert probs == sorted(probs, reverse=True)

    summary = evaluate_routing_decisions(batch, ["a", "b", "c"])
    assert summary["total_samples"] == 3
    assert summary["auto_coverage"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["auto_accuracy"] == 1.0
    assert summary["error_interception_rate"] == 1.0
    assert sum(t["count"] for t in summary["tiers"].values()) == 3
