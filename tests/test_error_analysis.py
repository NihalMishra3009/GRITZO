"""Unit tests for Phase 3 error, calibration, and routing analysis utilities."""

from __future__ import annotations

import numpy as np
from error_analysis import (
    analyze_zero_f1_classes,
    build_train_reference_stats,
    categorize_errors,
    compute_brier_score,
    compute_ece_bins,
    compute_margins,
    compute_nll,
    compute_risk_coverage,
    evaluate_thresholds,
    summarize_confidence_distributions,
)


def test_nll_and_brier_score_exact_values() -> None:
    perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_true = np.array([0, 1])
    assert compute_nll(perfect, y_true) < 1e-10
    assert compute_brier_score(perfect, y_true) == 0.0

    uniform = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert np.isclose(compute_nll(uniform, y_true), np.log(2.0))
    assert np.isclose(compute_brier_score(uniform, y_true), 0.5)


def test_compute_ece_bins_perfect_and_overconfident() -> None:
    conf_p = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    corr_p = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    res_p = compute_ece_bins(conf_p, corr_p, n_bins=10)
    assert res_p["ece"] == 0.0
    assert sum(b["count"] for b in res_p["bins"]) == 10

    corr_bad = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    res_bad = compute_ece_bins(conf_p, corr_bad, n_bins=10)
    assert np.isclose(res_bad["ece"], 0.9)
    assert np.isclose(res_bad["mean_signed_gap"], 0.9)


def test_compute_margins_and_distributions() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]])
    m = compute_margins(probs)
    assert np.allclose(m["top1"], [0.7, 0.4])
    assert np.allclose(m["top2"], [0.2, 0.35])
    assert np.allclose(m["margin"], [0.5, 0.05])

    dist = summarize_confidence_distributions(m["top1"], m["margin"], np.array([True, False]))
    assert dist["top1_confidence_correct"]["mean"] == 0.7
    assert dist["top1_confidence_incorrect"]["mean"] == 0.4


def test_risk_coverage_and_thresholds() -> None:
    conf = np.array([0.95, 0.80, 0.60, 0.30])
    corr = np.array([True, True, False, False])

    rc = compute_risk_coverage(conf, corr)
    assert rc["overall_risk"] == 0.5
    assert np.isclose(rc["aurc"], np.mean([0.0, 0.0, 1 / 3, 0.5]))

    rows = evaluate_thresholds(conf, corr, [0.0, 0.7, 0.99])
    assert rows[0]["auto_routed_pct"] == 100.0
    assert rows[0]["human_review_pct"] == 0.0
    assert rows[1]["auto_routed_count"] == 2
    assert rows[1]["auto_accuracy"] == 1.0
    assert rows[1]["errors_caught_by_review_pct"] == 100.0
    assert rows[2]["auto_routed_count"] == 0
    assert rows[2]["auto_accuracy"] is None


def test_categorize_errors_and_zero_f1_deep_dive() -> None:
    train_rows = [
        {"source_index": 0, "text": "card virtual broken", "label_name": "rare_a"},
        {"source_index": 1, "text": "card virtual get", "label_name": "common_b"},
        {"source_index": 2, "text": "card virtual order", "label_name": "common_b"},
        {"source_index": 3, "text": "card virtual new", "label_name": "common_b"},
        {"source_index": 4, "text": "pin blocked atm", "label_name": "other_c"},
    ]
    labels = ["rare_a", "common_b", "other_c"]
    ref = build_train_reference_stats(train_rows, labels)
    assert ref["train_row_count"] == 5

    val_rows = [
        {"source_index": 10, "text": "my virtual card broken", "label": 0},
        {"source_index": 11, "text": "pin blocked atm", "label": 2},
    ]
    probs = np.array([[0.25, 0.65, 0.10], [0.05, 0.05, 0.90]], dtype=np.float32)
    id2label = {0: "rare_a", 1: "common_b", 2: "other_c"}

    errs, summary = categorize_errors(val_rows, probs, id2label, ref)
    assert len(errs) == 1
    assert summary["total_errors"] == 1
    assert errs[0]["true_label_name"] == "rare_a"
    assert errs[0]["predicted_label_name"] == "common_b"
    assert errs[0]["true_class_rank"] == 2
    assert summary["true_label_in_top3_count"] == 1

    per_intent = [
        {"label_id": 0, "label_name": "rare_a", "f1": 0.0, "support": 1},
        {"label_id": 2, "label_name": "other_c", "f1": 1.0, "support": 1},
    ]
    zf1 = analyze_zero_f1_classes(val_rows, probs, id2label, per_intent, ref)
    assert list(zf1.keys()) == ["rare_a"]
    assert zf1["rare_a"]["predicted_as_counts"] == {"common_b": 1}
    assert zf1["rare_a"]["in_top3_count"] == 1
