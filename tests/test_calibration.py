"""Unit tests for Phase 5A post-hoc temperature scaling (scripts/calibration.py)."""

from __future__ import annotations

import calibration
import numpy as np
import pytest
from error_analysis.calibration import compute_nll


def test_softmax_with_temperature_properties() -> None:
    logits = np.array([[1000.0, 999.0, 998.0], [2.0, 0.5, -1.0]], dtype=np.float64)
    p1 = calibration.softmax_with_temperature(logits, 1.0)
    p2 = calibration.softmax_with_temperature(logits, 2.0)

    assert np.allclose(p1.sum(axis=1), 1.0)
    assert np.allclose(p2.sum(axis=1), 1.0)
    # T > 1 softens peak probability without altering argmax.
    assert np.all(p2.max(axis=1) < p1.max(axis=1))
    assert np.array_equal(np.argmax(p1, axis=1), np.argmax(p2, axis=1))

    with pytest.raises(ValueError, match="strictly positive"):
        calibration.softmax_with_temperature(logits, 0.0)


def test_fit_temperature_nll_reduces_overconfident_nll() -> None:
    rng = np.random.default_rng(42)
    base_logits = rng.normal(scale=1.5, size=(300, 5))
    true_probs = calibration.softmax_with_temperature(base_logits, 1.0)
    y_true = np.array([rng.choice(5, p=row) for row in true_probs], dtype=int)

    # Artificially overconfident logits (scaled by 2.5x).
    sharp_logits = base_logits * 2.5
    raw_nll = compute_nll(calibration.softmax_with_temperature(sharp_logits, 1.0), y_true)
    t_opt = calibration.fit_temperature_nll(sharp_logits, y_true)
    cal_nll = compute_nll(calibration.softmax_with_temperature(sharp_logits, t_opt), y_true)

    assert t_opt > 1.5
    assert cal_nll < raw_nll


def test_cross_fit_temperature_is_deterministic_and_preserves_shape() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(scale=2.0, size=(50, 5))
    y_true = np.array([i % 5 for i in range(50)], dtype=int)

    res_a = calibration.cross_fit_temperature(logits, y_true, n_splits=5, seed=42)
    res_b = calibration.cross_fit_temperature(logits, y_true, n_splits=5, seed=42)

    assert res_a["fold_temperatures"] == res_b["fold_temperatures"]
    assert res_a["oof_probs"].shape == logits.shape
    assert np.allclose(res_a["oof_probs"].sum(axis=1), 1.0)
    assert len(res_a["fold_details"]) == 5


def test_verify_ranking_preserved_detects_changes() -> None:
    raw = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
    scaled = calibration.softmax_with_temperature(np.log(raw), 1.8)
    check = calibration.verify_ranking_preserved(raw, scaled)
    assert check["top1_preserved"] is True
    assert check["full_ranking_preserved"] is True

    corrupted = np.array([[0.2, 0.7, 0.1], [0.1, 0.6, 0.3]])
    with pytest.raises(AssertionError, match="Top-1 prediction changed"):
        calibration.verify_ranking_preserved(raw, corrupted)
