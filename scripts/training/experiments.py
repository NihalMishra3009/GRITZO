"""Controlled experiment helpers: class weights, calibration metrics, and selection."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from error_analysis.calibration import (
    compute_brier_score,
    compute_ece_bins,
    compute_nll,
    compute_risk_coverage,
)


def compute_dampened_class_weights(
    train_rows: list[dict[str, Any]],
    num_labels: int,
    *,
    alpha: float = 0.25,
) -> list[float]:
    """Compute mild dampened inverse-frequency class weights strictly from training rows.

    Formula: ``raw_w[c] = (N / (K * count[c])) ** alpha``, normalized so ``mean(w) == 1.0``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if not train_rows or num_labels <= 0:
        raise ValueError("train_rows must be non-empty and num_labels > 0.")

    counts = Counter(int(row["label"]) for row in train_rows)
    missing = [c for c in range(num_labels) if counts.get(c, 0) == 0]
    if missing:
        raise ValueError(f"Missing training examples for class ID(s): {missing[:10]}")

    total = len(train_rows)
    raw = np.array(
        [(total / (num_labels * counts[c])) ** alpha for c in range(num_labels)],
        dtype=np.float64,
    )
    normalized = raw / raw.mean()
    return [round(float(x), 6) for x in normalized]


def compute_full_evaluation_summary(
    probs: np.ndarray,
    y_true: np.ndarray,
    per_intent_metrics: list[dict[str, Any]],
    aggregate_metrics: dict[str, Any],
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute exact calibration, top-3 accuracy, zero-F1 list, and risk-coverage stats."""
    y_pred = np.argmax(probs, axis=1)
    correct = y_pred == y_true
    confidences = probs[np.arange(len(y_true)), y_pred]

    top_k = min(3, probs.shape[1])
    top3_idx = np.argsort(-probs, axis=1)[:, :top_k]
    top3_hits = [int(yt) in top3_idx[i] for i, yt in enumerate(y_true)]
    top3_acc = float(np.mean(top3_hits)) if top3_hits else 0.0

    nll = compute_nll(probs, y_true)
    brier = compute_brier_score(probs, y_true)
    ece_info = compute_ece_bins(confidences, correct, n_bins=n_bins)
    risk_cov = compute_risk_coverage(confidences, correct)

    zero_f1 = [item["label_name"] for item in per_intent_metrics if float(item["f1"]) == 0.0]
    high_conf_errs = {
        f"ge_{thr:.2f}": int(((~correct) & (confidences >= thr)).sum())
        for thr in (0.70, 0.80, 0.90)
    }

    return {
        **aggregate_metrics,
        "top3_accuracy": round(top3_acc, 4),
        "zero_f1_count": len(zero_f1),
        "zero_f1_classes": zero_f1,
        "nll": round(nll, 6),
        "brier_score": round(brier, 6),
        "ece_15_bins": ece_info["ece"],
        "mce_15_bins": ece_info["mce"],
        "mean_signed_gap": ece_info["mean_signed_gap"],
        "mean_confidence": ece_info["mean_confidence"],
        "aurc": risk_cov["aurc"],
        "high_confidence_errors": high_conf_errs,
    }


def should_run_class_weighting(
    best_exp_entry: dict[str, Any],
    train_rows: list[dict[str, Any]],
    *,
    tail_percentile: int = 20,
    min_tail_f1_target: float = 0.85,
    max_macro_acc_gap: float = 0.015,
) -> tuple[bool, str]:
    """Decide transparently whether minority-class performance warrants EXP-006."""
    metrics = best_exp_entry["metrics"]
    if metrics["zero_f1_count"] > 0:
        return True, f"{metrics['zero_f1_count']} zero-F1 class(es) remain."

    train_counts = Counter(row["label_name"] for row in train_rows)
    tail_thr = float(np.percentile(list(train_counts.values()), tail_percentile))
    per_intent = best_exp_entry["per_intent"]
    tail_f1s = [
        item["f1"] for item in per_intent if train_counts.get(item["label_name"], 0) <= tail_thr
    ]
    mean_tail_f1 = float(np.mean(tail_f1s)) if tail_f1s else 1.0
    weak_tail = [
        item["label_name"]
        for item in per_intent
        if train_counts.get(item["label_name"], 0) <= tail_thr and item["f1"] < min_tail_f1_target
    ]
    macro_acc_gap = metrics["accuracy"] - metrics["macro_f1"]

    if weak_tail:
        return (
            True,
            f"{len(weak_tail)} tail class(es) (train <= {int(tail_thr)}) remain below "
            f"F1={min_tail_f1_target:.2f} (mean tail F1={mean_tail_f1:.4f}): "
            f"{', '.join(weak_tail[:5])}.",
        )
    if macro_acc_gap > max_macro_acc_gap:
        return (
            True,
            f"Accuracy minus Macro-F1 gap is {macro_acc_gap:.4f} (> {max_macro_acc_gap:.4f}).",
        )
    return (
        False,
        f"All tail classes meet F1 >= {min_tail_f1_target:.2f} "
        f"(mean tail F1={mean_tail_f1:.4f}, gap={macro_acc_gap:.4f}).",
    )


def sort_leaderboard(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank completed experiments primarily by Macro-F1, then Accuracy, then lower NLL."""
    completed = [e for e in entries if e.get("status") == "completed"]
    return sorted(
        completed,
        key=lambda e: (
            -float(e["metrics"]["macro_f1"]),
            -float(e["metrics"]["accuracy"]),
            float(e["metrics"]["nll"]),
        ),
    )
