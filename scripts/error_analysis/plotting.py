"""Matplotlib visualizations for Phase 3 baseline error and calibration analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def save_error_analysis_plots(
    *,
    out_dir: Path,
    confidences: np.ndarray,
    margins: np.ndarray,
    correct: np.ndarray,
    ece_result: dict[str, Any],
    nll: float,
    brier: float,
    risk_cov: dict[str, Any],
    threshold_rows: list[dict[str, Any]],
    error_summary: dict[str, Any],
    per_intent_metrics: list[dict[str, Any]],
    train_class_counts: dict[str, int],
) -> list[str]:
    """Generate and save the four Phase 3 diagnostic charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    corr_mask = np.asarray(correct, dtype=bool)
    err_mask = ~corr_mask

    # 1. Confidence & Top-1 vs Top-2 margin distributions.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bins = np.linspace(0.0, 1.0, 21)

    axes[0].hist(
        confidences[corr_mask],
        bins=bins,
        alpha=0.65,
        color="#2f855a",
        label=f"Correct (n={int(corr_mask.sum())})",
        density=True,
    )
    axes[0].hist(
        confidences[err_mask],
        bins=bins,
        alpha=0.65,
        color="#c53030",
        label=f"Incorrect (n={int(err_mask.sum())})",
        density=True,
    )
    axes[0].set_title("Top-1 Confidence Density (Correct vs Incorrect)")
    axes[0].set_xlabel("Top-1 Softmax Probability")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(
        margins[corr_mask],
        bins=bins,
        alpha=0.65,
        color="#2b6cb0",
        label=f"Correct (median={np.median(margins[corr_mask]):.2f})",
        density=True,
    )
    axes[1].hist(
        margins[err_mask],
        bins=bins,
        alpha=0.65,
        color="#dd6b20",
        label=f"Incorrect (median={np.median(margins[err_mask]):.2f})",
        density=True,
    )
    axes[1].set_title("Top-1 minus Top-2 Probability Margin Density")
    axes[1].set_xlabel("Probability Margin")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle("Baseline Confidence & Margin Separation (Validation, n = 2,001)", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "confidence_and_margin_distributions.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Reliability diagram + sample count histogram.
    bins_data = ece_result["bins"]
    centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins_data]
    width = 1.0 / ece_result["n_bins"]
    accs = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins_data]
    confs = [b["mean_confidence"] if b["mean_confidence"] is not None else 0.0 for b in bins_data]
    cnts = [b["count"] for b in bins_data]

    fig, axes = plt.subplots(
        2, 1, figsize=(8.5, 7.2), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#1a202c", label="Perfect calibration")
    axes[0].bar(
        centers,
        accs,
        width=width * 0.88,
        color="#2b6cb0",
        alpha=0.82,
        edgecolor="white",
        label="Observed accuracy",
    )
    for c, acc, conf, cnt in zip(centers, accs, confs, cnts, strict=True):
        if cnt > 0 and abs(conf - acc) > 0.01:
            axes[0].plot([c, c], [acc, conf], color="#c53030", linewidth=2.0, alpha=0.8)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title(
        f"Reliability Diagram ({ece_result['n_bins']} bins) — "
        f"ECE={ece_result['ece']:.4f} | Brier={brier:.4f} | NLL={nll:.4f}"
    )
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    axes[1].bar(centers, cnts, width=width * 0.88, color="#4a5568", alpha=0.85)
    axes[1].set_xlabel("Confidence Bin")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p2 = out_dir / "reliability_diagram.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Risk-coverage curve & threshold routing trade-off.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(risk_cov["coverages"], risk_cov["risks"], color="#c53030", linewidth=2.0)
    axes[0].set_title(f"Risk-Coverage Curve (AURC = {risk_cov['aurc']:.4f})")
    axes[0].set_xlabel("Coverage (Fraction Auto-Routed)")
    axes[0].set_ylabel("Selective Risk (Error Rate)")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, max(0.25, float(np.max(risk_cov["risks"])) * 1.15))
    axes[0].grid(alpha=0.25)

    thrs = [r["threshold"] for r in threshold_rows if r["auto_accuracy"] is not None]
    auto_accs = [
        r["auto_accuracy"] * 100.0 for r in threshold_rows if r["auto_accuracy"] is not None
    ]
    review_pcts = [r["human_review_pct"] for r in threshold_rows if r["auto_accuracy"] is not None]
    axes[1].plot(thrs, auto_accs, marker="o", color="#2f855a", label="Auto-Routed Accuracy (%)")
    axes[1].plot(thrs, review_pcts, marker="s", color="#dd6b20", label="Human Review Rate (%)")
    axes[1].set_title("Confidence Threshold vs Auto-Accuracy & Review Rate")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(loc="center left")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Selective Prediction & Human-in-the-Loop Routing Analysis", fontsize=12)
    fig.tight_layout()
    p3 = out_dir / "risk_coverage_and_thresholds.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Primary error categories + weakest 15 intents annotated with train support.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.35]})

    cats = sorted(error_summary["primary_category_counts"].items(), key=lambda kv: kv[1])
    cat_labels = [k.replace("_", " ") for k, _ in cats]
    cat_vals = [v for _, v in cats]
    y_cat = np.arange(len(cat_labels))
    axes[0].barh(y_cat, cat_vals, color="#4a5568", height=0.65)
    for y, v in zip(y_cat, cat_vals, strict=True):
        axes[0].text(v + 2, y, str(v), va="center", fontsize=8.5)
    axes[0].set_yticks(y_cat)
    axes[0].set_yticklabels(cat_labels, fontsize=9)
    axes[0].set_xlim(0, max(cat_vals) * 1.18 if cat_vals else 10)
    axes[0].set_xlabel("Error count (primary bucket, n = 353)")
    axes[0].set_title("Validation Errors by Primary Category")
    axes[0].grid(axis="x", alpha=0.25)

    weakest = sorted(per_intent_metrics, key=lambda x: (x["f1"], x["support"]))[:15]
    w_labels = [
        f"{w['label_name']} (tr={train_class_counts.get(w['label_name'], 0)}, val={w['support']})"
        for w in weakest
    ]
    w_f1 = [w["f1"] for w in weakest]
    y_w = np.arange(len(w_labels))
    colors = ["#c53030" if f == 0.0 else "#dd6b20" if f < 0.6 else "#2b6cb0" for f in w_f1]
    axes[1].barh(y_w, w_f1, color=colors, height=0.7)
    for y, f in zip(y_w, w_f1, strict=True):
        axes[1].text(f + 0.015, y, f"{f:.2f}", va="center", fontsize=8)
    axes[1].set_yticks(y_w)
    axes[1].set_yticklabels(w_labels, fontsize=8)
    axes[1].set_xlim(0, 1.0)
    axes[1].set_xlabel("Validation F1")
    axes[1].set_title("Weakest 15 Intents by F1 (with Train/Val Support)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    p4 = out_dir / "error_categories_and_weakest_intents.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved
