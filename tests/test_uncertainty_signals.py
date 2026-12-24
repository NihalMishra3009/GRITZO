"""Unit tests for Phase 5B.1 uncertainty signals and evaluation utilities."""

from __future__ import annotations

import numpy as np
import pytest
from uncertainty import (
    calibrated_max_prob,
    compute_all_uncertainty_signals,
    energy_score,
    evaluate_error_detection,
    evaluate_signal_combinations,
    normalized_entropy,
    top1_top2_margin,
)


def test_signal_properties_and_ranges() -> None:
    logits = np.array([[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)

    msp = calibrated_max_prob(probs)
    margin = top1_top2_margin(probs)
    ent = normalized_entropy(probs)
    eng = energy_score(logits, temperature=1.25)

    # Row 0 is peaked (certain); row 1 is uniform (maximally uncertain).
    assert msp[0] > msp[1]
    assert np.isclose(msp[1], 0.25)
    assert margin[0] > margin[1]
    assert np.isclose(margin[1], 0.0)
    assert 0.0 <= ent[0] < 0.01
    assert np.isclose(ent[1], 1.0, atol=1e-6)
    # Higher (less negative) energy indicates greater uncertainty.
    assert eng[1] > eng[0]

    with pytest.raises(ValueError, match="strictly positive"):
        energy_score(logits, temperature=0.0)


def test_energy_score_numerical_stability_with_large_logits() -> None:
    huge_logits = np.array([[1000.0, 999.0, 998.0]], dtype=np.float64)
    eng = energy_score(huge_logits, temperature=1.0)
    assert np.isfinite(eng).all()
    assert np.isclose(eng[0], -1000.4076, atol=1e-3)


def test_compute_all_uncertainty_signals_orientation() -> None:
    logits = np.array([[5.0, 0.0, -1.0], [0.1, 0.0, -0.1]], dtype=np.float64)
    probs = np.array([[0.99, 0.008, 0.002], [0.37, 0.33, 0.30]], dtype=np.float64)
    sigs = compute_all_uncertainty_signals(logits, probs, temperature=1.25)

    assert set(sigs.keys()) == {
        "msp_uncertainty",
        "margin_uncertainty",
        "normalized_entropy",
        "energy",
    }
    # All signals are aligned: higher score on the uncertain row [1].
    for vec in sigs.values():
        assert vec[1] > vec[0]


def test_evaluate_error_detection_and_combinations() -> None:
    rng = np.random.default_rng(42)
    n = 100
    is_err = np.array([0] * 80 + [1] * 20, dtype=int)
    # Make errors clearly have higher uncertainty scores.
    logits = np.where(
        is_err[:, None] == 0,
        np.array([4.0, 0.0, 0.0]) + rng.normal(scale=0.3, size=(n, 3)),
        np.array([0.3, 0.2, 0.0]) + rng.normal(scale=0.3, size=(n, 3)),
    )
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    sigs = compute_all_uncertainty_signals(logits, probs, temperature=1.0)

    res = evaluate_error_detection(sigs["msp_uncertainty"], is_err)
    assert res["auroc"] > 0.95
    assert res["auprc"] > 0.90
    assert res["aurc"] < 0.05

    combos, all_metrics = evaluate_signal_combinations(sigs, is_err, n_splits=5, seed=42)
    assert "combo_avg_msp_margin" in combos
    assert "combo_lr_all4_oof" in combos
    assert len(all_metrics) == 7
    assert all_metrics["combo_lr_all4_oof"]["auroc"] > 0.95
