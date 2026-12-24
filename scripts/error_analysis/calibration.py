"""Exact calibration, margin, risk-coverage, and threshold-routing metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_nll(probs: np.ndarray, y_true: np.ndarray, *, eps: float = 1e-12) -> float:
    """Compute exact multi-class negative log-likelihood from full probability matrix."""
    if probs.ndim != 2 or len(probs) != len(y_true):
        raise ValueError("probs must be 2D and aligned with y_true.")
    true_probs = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(true_probs)))


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute exact multi-class Brier score: mean(sum_c (p_c - y_c)^2)."""
    if probs.ndim != 2 or len(probs) != len(y_true):
        raise ValueError("probs must be 2D and aligned with y_true.")
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)))


def compute_ece_bins(
    confidences: np.ndarray,
    correct: np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error (ECE), MCE, and bin details."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(conf)
    if n == 0 or len(corr) != n:
        raise ValueError("confidences and correct must be non-empty and equal length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    weighted_signed_gap = 0.0

    for idx in range(n_bins):
        low, high = float(edges[idx]), float(edges[idx + 1])
        mask = (conf >= low) & (conf <= high) if idx == 0 else (conf > low) & (conf <= high)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_index": idx,
                    "lower": round(low, 4),
                    "upper": round(high, 4),
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue

        mean_conf = float(conf[mask].mean())
        acc = float(corr[mask].mean())
        signed_gap = mean_conf - acc
        abs_gap = abs(signed_gap)
        weight = count / n
        ece += weight * abs_gap
        weighted_signed_gap += weight * signed_gap
        mce = max(mce, abs_gap)

        bins.append(
            {
                "bin_index": idx,
                "lower": round(low, 4),
                "upper": round(high, 4),
                "count": count,
                "mean_confidence": round(mean_conf, 4),
                "accuracy": round(acc, 4),
                "gap": round(signed_gap, 4),
            }
        )

    return {
        "n_bins": n_bins,
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "mean_signed_gap": round(float(weighted_signed_gap), 6),
        "mean_confidence": round(float(conf.mean()), 6),
        "overall_accuracy": round(float(corr.mean()), 6),
        "bins": bins,
    }


def compute_margins(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Return top-1 prob, top-2 prob, and (top-1 - top-2) margin per sample."""
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be 2D with at least 2 classes.")
    part = np.sort(probs, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    return {"top1": top1, "top2": top2, "margin": top1 - top2}


def compute_risk_coverage(
    confidences: np.ndarray,
    correct: np.ndarray,
) -> dict[str, Any]:
    """Compute selective prediction risk-coverage curve and AURC."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf, kind="mergesort")
    sorted_errors = 1.0 - corr[order]
    n = len(sorted_errors)
    if n == 0:
        raise ValueError("Empty input to compute_risk_coverage.")

    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    cum_errors = np.cumsum(sorted_errors)
    risks = cum_errors / np.arange(1, n + 1, dtype=np.float64)
    # Trapezoidal integration over coverage (0 -> 1); prepend (0, risks[0]) safely?
    # Standard discrete AURC averages selective risk across all n prefix sizes.
    aurc = float(np.mean(risks))

    # Subsample curve cleanly for JSON storage while keeping exact endpoints.
    sample_idx = np.unique(
        np.concatenate(([0], np.linspace(0, n - 1, min(100, n), dtype=int), [n - 1]))
    )
    return {
        "aurc": round(aurc, 6),
        "overall_risk": round(float(risks[-1]), 6),
        "coverages": coverages,
        "risks": risks,
        "sampled_points": [
            {
                "coverage": round(float(coverages[i]), 4),
                "risk": round(float(risks[i]), 4),
                "accuracy": round(float(1.0 - risks[i]), 4),
            }
            for i in sample_idx
        ],
    }


def evaluate_thresholds(
    confidences: np.ndarray,
    correct: np.ndarray,
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Evaluate auto-routing accuracy and human-review workload across thresholds."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    n = len(conf)
    total_errors = int((~corr).sum())

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        auto_mask = conf >= thr
        review_mask = ~auto_mask
        auto_count = int(auto_mask.sum())
        review_count = int(review_mask.sum())
        auto_errors = int((auto_mask & ~corr).sum())
        caught_errors = int((review_mask & ~corr).sum())

        auto_acc = float(corr[auto_mask].mean()) if auto_count else None
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "auto_routed_count": auto_count,
                "auto_routed_pct": round(100.0 * auto_count / n, 2),
                "auto_accuracy": round(auto_acc, 4) if auto_acc is not None else None,
                "auto_error_count": auto_errors,
                "auto_error_rate_pct": (
                    round(100.0 * auto_errors / auto_count, 2) if auto_count else None
                ),
                "human_review_count": review_count,
                "human_review_pct": round(100.0 * review_count / n, 2),
                "errors_caught_by_review_pct": (
                    round(100.0 * caught_errors / total_errors, 2) if total_errors else 0.0
                ),
            }
        )
    return rows
