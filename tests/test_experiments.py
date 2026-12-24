"""Unit tests for Phase 4 controlled experiment helpers and trainer extensions."""

from __future__ import annotations

import numpy as np
import pytest
from training.experiments import (
    compute_dampened_class_weights,
    compute_full_evaluation_summary,
    should_run_class_weighting,
    sort_leaderboard,
)


def test_compute_dampened_class_weights_math_and_normalization() -> None:
    rows = [{"label": 0}] * 10 + [{"label": 1}] * 160
    weights = compute_dampened_class_weights(rows, num_labels=2, alpha=0.25)

    assert len(weights) == 2
    assert np.isclose(np.mean(weights), 1.0, atol=1e-5)
    # Raw inverse ratio is 16x; with alpha=0.25 ratio must be 16^0.25 == 2.0.
    assert np.isclose(weights[0] / weights[1], 2.0, atol=1e-4)


def test_compute_dampened_class_weights_validates_inputs() -> None:
    with pytest.raises(ValueError, match="Missing training examples"):
        compute_dampened_class_weights([{"label": 0}], num_labels=2, alpha=0.25)
    with pytest.raises(ValueError, match="alpha"):
        compute_dampened_class_weights([{"label": 0}], num_labels=1, alpha=1.5)


def test_compute_full_evaluation_summary_top3_and_zero_f1() -> None:
    probs = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.4, 0.35, 0.25],
            [0.1, 0.2, 0.7],
        ],
        dtype=np.float32,
    )
    y_true = np.array([0, 2, 2], dtype=int)
    per_intent = [
        {"label_id": 0, "label_name": "a", "f1": 0.67},
        {"label_id": 1, "label_name": "b", "f1": 0.0},
        {"label_id": 2, "label_name": "c", "f1": 0.67},
    ]
    agg = {"accuracy": 0.6667, "macro_f1": 0.4444, "num_errors": 1}

    out = compute_full_evaluation_summary(probs, y_true, per_intent, agg, n_bins=5)

    assert out["top3_accuracy"] == 1.0
    assert out["zero_f1_count"] == 1
    assert out["zero_f1_classes"] == ["b"]
    assert out["high_confidence_errors"]["ge_0.70"] == 0
    assert out["nll"] > 0.0
    assert out["brier_score"] > 0.0


def test_should_run_class_weighting_trigger_logic() -> None:
    train_rows = [{"label_name": f"c{i}"} for i in range(4) for _ in range(100)] + [
        {"label_name": "tail"} for _ in range(20)
    ]
    entry_weak = {
        "metrics": {"zero_f1_count": 0, "accuracy": 0.90, "macro_f1": 0.89},
        "per_intent": [{"label_name": "tail", "f1": 0.70}],
    }
    trig, reason = should_run_class_weighting(entry_weak, train_rows, min_tail_f1_target=0.85)
    assert trig is True
    assert "tail" in reason

    entry_strong = {
        "metrics": {"zero_f1_count": 0, "accuracy": 0.93, "macro_f1": 0.925},
        "per_intent": [{"label_name": "tail", "f1": 0.90}],
    }
    trig2, _ = should_run_class_weighting(entry_strong, train_rows, min_tail_f1_target=0.85)
    assert trig2 is False


def test_sort_leaderboard_prioritizes_macro_f1_and_skips_failed() -> None:
    entries = [
        {
            "exp_id": "A",
            "status": "completed",
            "metrics": {"macro_f1": 0.80, "accuracy": 0.85, "nll": 0.9},
        },
        {"exp_id": "B", "status": "failed"},
        {
            "exp_id": "C",
            "status": "completed",
            "metrics": {"macro_f1": 0.90, "accuracy": 0.91, "nll": 0.4},
        },
        {
            "exp_id": "D",
            "status": "completed",
            "metrics": {"macro_f1": 0.90, "accuracy": 0.92, "nll": 0.5},
        },
    ]
    ranked = sort_leaderboard(entries)
    assert [e["exp_id"] for e in ranked] == ["D", "C", "A"]
