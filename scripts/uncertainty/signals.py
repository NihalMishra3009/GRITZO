"""Independently testable uncertainty signals and error-detection evaluation.

Reuses ``error_analysis.calibration.compute_margins`` and
``error_analysis.calibration.compute_risk_coverage`` without duplicating logic.

Score orientation convention for error detection (positive class = misclassification):
- ``msp_uncertainty``: ``1 - max(p)`` (higher = more uncertain)
- ``margin_uncertainty``: ``1 - (p_top1 - p_top2)`` (higher = more uncertain)
- ``normalized_entropy``: ``-sum(p * log(p)) / log(K)`` in ``[0, 1]`` (higher = more uncertain)
- ``energy``: ``-T * logsumexp(z / T)`` (higher / less negative = more uncertain / OOD-like)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from error_analysis.calibration import compute_margins, compute_risk_coverage

SIGNAL_DIRECTIONS: dict[str, str] = {
    "msp_uncertainty": "higher = more uncertain (1 - calibrated max prob)",
    "margin_uncertainty": "higher = more uncertain (1 - top1/top2 prob margin)",
    "normalized_entropy": "higher = more uncertain (H(p) / log(K), range [0, 1])",
    "energy": "higher = more uncertain (-T * logsumexp(logits / T))",
}


def calibrated_max_prob(probs: np.ndarray) -> np.ndarray:
    """Return top-1 probability per row (higher = more certain)."""
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be 2D with at least 2 classes.")
    return np.max(probs, axis=1)


def top1_top2_margin(probs: np.ndarray) -> np.ndarray:
    """Return ``top1 - top2`` probability margin using shared error-analysis helper."""
    return compute_margins(probs)["margin"]


def normalized_entropy(probs: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Return predictive Shannon entropy normalized by ``log(K)`` into ``[0, 1]``."""
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be 2D with at least 2 classes.")
    clipped = np.clip(probs.astype(np.float64), eps, 1.0)
    ent = -np.sum(clipped * np.log(clipped), axis=1)
    return ent / np.log(float(probs.shape[1]))


def energy_score(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Compute free-energy score ``-T * logsumexp(logits / T)`` (higher = more uncertain)."""
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must be 2D with at least 2 classes.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")
    scaled = logits.astype(np.float64) / float(temperature)
    max_val = np.max(scaled, axis=1, keepdims=True)
    lse = max_val.squeeze(axis=1) + np.log(np.sum(np.exp(scaled - max_val), axis=1))
    return -float(temperature) * lse


def compute_all_uncertainty_signals(
    logits: np.ndarray,
    probs: np.ndarray,
    *,
    temperature: float,
) -> dict[str, np.ndarray]:
    """Compute all four aligned uncertainty scores (higher = more uncertain)."""
    msp = calibrated_max_prob(probs)
    margin = top1_top2_margin(probs)
    return {
        "msp_uncertainty": 1.0 - msp,
        "margin_uncertainty": 1.0 - margin,
        "normalized_entropy": normalized_entropy(probs),
        "energy": energy_score(logits, temperature=temperature),
    }


def evaluate_error_detection(
    uncertainty_scores: np.ndarray,
    is_error: np.ndarray,
    *,
    coverages_at: tuple[float, ...] = (0.70, 0.80, 0.90, 0.95),
) -> dict[str, Any]:
    """Evaluate one uncertainty signal (higher = error) against binary error labels."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(uncertainty_scores, dtype=np.float64)
    y_err = np.asarray(is_error, dtype=int)
    if scores.shape != y_err.shape or len(scores) == 0:
        raise ValueError("uncertainty_scores and is_error must be non-empty and same shape.")

    auroc = float(roc_auc_score(y_err, scores))
    auprc = float(average_precision_score(y_err, scores))

    # compute_risk_coverage expects higher = MORE confident, so negate uncertainty.
    rc = compute_risk_coverage(-scores, y_err == 0)
    risk_at: dict[str, float] = {}
    for target_cov in coverages_at:
        idx = int(np.searchsorted(rc["coverages"], target_cov, side="left"))
        idx = min(idx, len(rc["risks"]) - 1)
        risk_at[f"{int(round(target_cov * 100))}pct"] = round(float(rc["risks"][idx]), 4)

    return {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "aurc": round(float(rc["aurc"]), 6),
        "risk_at_coverage": risk_at,
        "mean_correct": round(float(scores[y_err == 0].mean()), 4),
        "mean_incorrect": round(float(scores[y_err == 1].mean()), 4),
        "median_correct": round(float(np.median(scores[y_err == 0])), 4),
        "median_incorrect": round(float(np.median(scores[y_err == 1])), 4),
    }


def _cross_fit_logistic_combo(
    features: np.ndarray,
    y_err: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Out-of-fold probability of error via standardized LogisticRegression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(y_err), dtype=np.float64)

    for fit_idx, eval_idx in skf.split(features, y_err):
        scaler = StandardScaler()
        x_fit = scaler.fit_transform(features[fit_idx])
        x_eval = scaler.transform(features[eval_idx])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(x_fit, y_err[fit_idx])
        oof_scores[eval_idx] = clf.predict_proba(x_eval)[:, 1]
    return oof_scores


def evaluate_signal_combinations(
    signals: dict[str, np.ndarray],
    is_error: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Compare individual signals with simple heuristic and cross-fitted combinations."""
    y_err = np.asarray(is_error, dtype=int)
    combos: dict[str, np.ndarray] = {
        "combo_avg_msp_margin": 0.5 * (signals["msp_uncertainty"] + signals["margin_uncertainty"]),
        "combo_lr_msp_energy_oof": _cross_fit_logistic_combo(
            np.column_stack([signals["msp_uncertainty"], signals["energy"]]),
            y_err,
            n_splits=n_splits,
            seed=seed,
        ),
        "combo_lr_all4_oof": _cross_fit_logistic_combo(
            np.column_stack(
                [
                    signals["msp_uncertainty"],
                    signals["margin_uncertainty"],
                    signals["normalized_entropy"],
                    signals["energy"],
                ]
            ),
            y_err,
            n_splits=n_splits,
            seed=seed,
        ),
    }

    metrics: dict[str, dict[str, Any]] = {}
    for name, vec in {**signals, **combos}.items():
        metrics[name] = evaluate_error_detection(vec, y_err)
    return combos, metrics
