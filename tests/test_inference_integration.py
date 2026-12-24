"""End-to-end offline integration tests for Phase 5D inference & policy exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inference import DEFAULT_POLICY_PATH, IntentFitPredictor, benchmark_inference  # noqa: E402
from routing import RoutingAction, RoutingPolicyConfig  # noqa: E402


def test_exported_runtime_policies_are_valid_and_ordered() -> None:
    eff = RoutingPolicyConfig.load(ROOT_DIR / "configs" / "policy_efficiency_975.json")
    bal = RoutingPolicyConfig.load(DEFAULT_POLICY_PATH)
    strict = RoutingPolicyConfig.load(ROOT_DIR / "configs" / "policy_strict_990.json")

    assert eff.fit_scope == "dev_val_full_fit"
    assert bal.fit_scope == "dev_val_full_fit"
    assert strict.fit_scope == "dev_val_full_fit"
    assert eff.auto_min_msp <= bal.auto_min_msp <= strict.auto_min_msp
    assert eff.auto_min_margin <= bal.auto_min_margin <= strict.auto_min_margin
    assert eff.policy_id == "POLICY-EFFICIENCY-975"
    assert bal.policy_id == "POLICY-BALANCED-980"
    assert strict.policy_id == "POLICY-STRICT-990"


def test_offline_predictor_end_to_end_and_batch_consistency() -> None:
    ckpt_dir = ROOT_DIR / "checkpoints" / "exp005_e8_lr5e5" / "best"
    if not ckpt_dir.exists():
        pytest.skip("EXP-005 checkpoint not available locally.")

    predictor = IntentFitPredictor()
    queries = [
        "My new debit card arrived today, how do I activate it?",
        "I noticed a card payment I do not recognize on my statement.",
        "Can you recommend a good Italian restaurant near the airport?",
        "atm ate my crd pls help me get it bck",
    ]
    out_single = [predictor.predict(q) for q in queries]
    out_batch = predictor.predict_batch(queries)

    required_keys = {
        "action",
        "reason_code",
        "predicted_intent",
        "support_team",
        "risk_tier",
        "calibrated_confidence",
        "top1_top2_margin",
        "normalized_entropy",
        "energy",
        "top_k_candidates",
        "requires_human_review",
        "explanation",
        "limitation_note",
        "input_text",
        "policy_id",
        "model_id",
        "temperature",
    }
    valid_actions = {a.value for a in RoutingAction}

    for s, b in zip(out_single, out_batch, strict=True):
        assert required_keys.issubset(s.keys())
        assert s["action"] in valid_actions
        assert s["action"] != "out_of_scope_reject"
        assert len(s["top_k_candidates"]) == 3
        assert s["support_team"] is not None
        assert s["risk_tier"] in {"low", "medium", "high"}
        assert s["explanation"]
        assert s["predicted_intent"] == b["predicted_intent"]
        assert s["action"] == b["action"]
        assert abs(s["calibrated_confidence"] - b["calibrated_confidence"]) <= 1e-3

    # Clear in-scope query should resolve to activate_my_card on cards_fulfillment.
    assert out_batch[0]["predicted_intent"] == "activate_my_card"
    assert out_batch[0]["support_team"] == "cards_fulfillment"
    assert out_batch[0]["action"] == RoutingAction.AUTO_HANDLE.value

    # Unrelated query must never be auto-handled or outright rejected.
    assert out_batch[2]["action"] != RoutingAction.AUTO_HANDLE.value
    assert out_batch[2]["requires_human_review"] is True

    # Empty string rejected cleanly.
    with pytest.raises(ValueError, match="non-empty"):
        predictor.predict("   ")

    # Quick benchmark check.
    bench = benchmark_inference(predictor, queries, single_runs=4)
    assert bench["consistency"]["intent_matches"] == len(queries)
    assert bench["consistency"]["action_matches"] == len(queries)
    assert bench["single_latency_ms"]["mean"] > 0.0

    # Verify policy metadata file matches checkpoint's saved calibration ref.
    cal = json.loads((ROOT_DIR / "configs" / "calibration_exp005.json").read_text(encoding="utf-8"))
    assert predictor.policy.temperature == pytest.approx(cal["temperature_final"])
