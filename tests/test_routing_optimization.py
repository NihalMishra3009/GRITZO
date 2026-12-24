"""Unit tests for Phase 5C.2 support-team map, cross-fit optimizer, and cost model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from routing import (  # noqa: E402
    OperationalCostConfig,
    compute_cost_per_1000,
    cross_fit_optimize_policy,
    fit_thresholds_for_target,
    load_support_team_map,
    predict_policy_masks,
    run_cost_sensitivity,
)


def test_support_team_map_covers_all_77_banking77_intents() -> None:
    lm = json.loads((ROOT_DIR / "data" / "splits" / "label_map.json").read_text(encoding="utf-8"))
    expected = set(lm["id2label"].values())
    team_map = load_support_team_map(
        ROOT_DIR / "configs" / "support_team_map.json",
        expected_intents=expected,
    )
    assert len(team_map.intent_to_team) == 77
    assert len(team_map.team_descriptions) == 7
    assert team_map.team_for("card_arrival") == team_map.team_for("card_delivery_estimate")
    assert team_map.risk_for("compromised_card") == "high"
    assert team_map.risk_for("Refund_not_showing_up") == "medium"
    assert team_map.risk_for("reverted_card_payment?") == "medium"

    with pytest.raises(ValueError, match="mismatch"):
        load_support_team_map(
            ROOT_DIR / "configs" / "support_team_map.json",
            expected_intents=expected | {"nonexistent_intent"},
        )


def test_fit_predict_and_cost_model() -> None:
    rng = np.random.default_rng(7)
    n = 120
    correct = np.array([True] * 100 + [False] * 20)
    msp = np.where(correct, rng.uniform(0.88, 0.99, n), rng.uniform(0.35, 0.72, n))
    margin = np.where(correct, rng.uniform(0.75, 0.98, n), rng.uniform(0.05, 0.45, n))
    energy = np.where(correct, rng.uniform(-8.5, -6.0, n), rng.uniform(-5.5, -2.5, n))

    fit_e = fit_thresholds_for_target(
        "energy_guarded",
        msp=msp,
        margin=margin,
        energy=energy,
        intent_correct=correct,
        target_accuracy=0.98,
        energy_quantile=0.95,
    )
    assert fit_e["fit_target_achieved"] is True
    assert fit_e["tau_energy"] is not None

    auto, sus_oos = predict_policy_masks(
        "energy_guarded",
        msp=msp,
        margin=margin,
        energy=energy,
        thresholds=fit_e,
    )
    assert not np.any(auto & sus_oos)

    cost_cfg = OperationalCostConfig(
        auto_handle_cost=1.0,
        manual_review_cost=10.0,
        wrong_auto_base_cost=50.0,
    )
    c = compute_cost_per_1000(
        is_auto=np.array([True, False]),
        intent_correct=np.array([False, True]),
        risk_tiers=["high", "low"],
        cost_cfg=cost_cfg,
    )
    # Query 0: 1 + 50*2.5 = 126; Query 1: 10; total = 136 -> 68000 per 1000.
    assert c == pytest.approx(68000.0)


def test_cross_fit_separates_intent_and_team_accuracy() -> None:
    lm = json.loads((ROOT_DIR / "data" / "splits" / "label_map.json").read_text(encoding="utf-8"))
    team_map = load_support_team_map(
        ROOT_DIR / "configs" / "support_team_map.json",
        expected_intents=set(lm["id2label"].values()),
    )
    # 60 rows: 40 exact correct, 10 same-team intent swaps, 10 cross-team errors.
    true_intents = (
        ["card_arrival"] * 20
        + ["lost_or_stolen_card"] * 20
        + ["card_arrival"] * 10
        + ["exchange_rate"] * 10
    )
    pred_intents = (
        ["card_arrival"] * 20
        + ["lost_or_stolen_card"] * 20
        + ["card_delivery_estimate"] * 10  # same team!
        + ["card_arrival"] * 10  # cross-team!
    )
    y_ids = np.array([0] * 30 + [1] * 30)
    msp = np.array([0.96] * 40 + [0.80] * 10 + [0.40] * 10)
    margin = np.array([0.92] * 40 + [0.60] * 10 + [0.10] * 10)
    energy = np.array([-8.0] * 40 + [-6.0] * 10 + [-3.0] * 10)

    run_base = cross_fit_optimize_policy(
        "always_route",
        msp=msp,
        margin=margin,
        energy=energy,
        y_true_ids=y_ids,
        pred_intents=pred_intents,
        true_intents=true_intents,
        team_map=team_map,
        target_accuracy=0.98,
        cost_cfg=OperationalCostConfig(),
        n_splits=5,
        seed=42,
    )
    bm = run_base["oof_metrics"]
    assert bm["auto_intent_accuracy"] == pytest.approx(40 / 60, abs=1e-4)
    assert bm["auto_team_accuracy"] == pytest.approx(50 / 60, abs=1e-4)
    assert bm["auto_team_accuracy"] > bm["auto_intent_accuracy"]

    scen = run_cost_sensitivity(
        [run_base],
        intent_correct=np.array([p == t for p, t in zip(pred_intents, true_intents, strict=True)]),
        risk_tiers=[team_map.risk_for(t) for t in true_intents],
        wrong_auto_costs=(20.0, 50.0),
        review_costs=(10.0,),
    )
    assert len(scen) == 2
    assert scen[1]["costs"]["always_route"] > scen[0]["costs"]["always_route"]
