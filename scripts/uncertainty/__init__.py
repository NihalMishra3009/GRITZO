"""Uncertainty signals and error-detection evaluation utilities (Phase 5B.1)."""

from .signals import (
    SIGNAL_DIRECTIONS,
    calibrated_max_prob,
    compute_all_uncertainty_signals,
    energy_score,
    evaluate_error_detection,
    evaluate_signal_combinations,
    normalized_entropy,
    top1_top2_margin,
)

__all__ = [
    "SIGNAL_DIRECTIONS",
    "calibrated_max_prob",
    "compute_all_uncertainty_signals",
    "energy_score",
    "evaluate_error_detection",
    "evaluate_signal_combinations",
    "normalized_entropy",
    "top1_top2_margin",
]
