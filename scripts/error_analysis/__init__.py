"""Modular error, calibration, and routing analysis utilities for IntentFit."""

from .calibration import (
    compute_brier_score,
    compute_ece_bins,
    compute_margins,
    compute_nll,
    compute_risk_coverage,
    evaluate_thresholds,
)
from .categorizer import (
    analyze_zero_f1_classes,
    build_train_reference_stats,
    categorize_errors,
    summarize_confidence_distributions,
)
from .plotting import save_error_analysis_plots

__all__ = [
    "analyze_zero_f1_classes",
    "build_train_reference_stats",
    "categorize_errors",
    "compute_brier_score",
    "compute_ece_bins",
    "compute_margins",
    "compute_nll",
    "compute_risk_coverage",
    "evaluate_thresholds",
    "save_error_analysis_plots",
    "summarize_confidence_distributions",
]
