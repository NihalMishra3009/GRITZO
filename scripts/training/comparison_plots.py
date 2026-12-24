"""Comparative visualization helpers for Phase 4 controlled experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from error_analysis.calibration import compute_ece_bins, compute_risk_coverage


def save_experiment_comparison_plots(
    *,
    out_dir: Path,
    entries: list[dict[str, Any]],
    baseline_entry: dict[str, Any],
    best_entry: dict[str, Any],
    probs_by_exp: dict[str, np.ndarray],
    cm_baseline: np.ndarray,
    cm_best: np.ndarray,
    y_true: np.ndarray,
    label_names: list[str],
    train_class_counts: dict[str, int],
) -> list[str]:
    """Generate the comparative Phase 4 diagnostic figures from real measured outputs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    exp_ids = [e["exp_id"] for e in entries]
    accs = [e["metrics"]["accuracy"] * 100.0 for e in entries]
    mf1s = [e["metrics"]["macro_f1"] * 100.0 for e in entries]
    wf1s = [e["metrics"]["weighted_f1"] * 100.0 for e in entries]
    eces = [e["metrics"]["ece_15_bins"] for e in entries]
    durs = [e["total_duration_sec"] for e in entries]
    vrams = [e["peak_vram_mib"] for e in entries]

    # 1. Accuracy, Macro-F1, and Weighted-F1 comparison bar chart.
    x = np.arange(len(exp_ids))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, accs, w, label="Accuracy (%)", color="#2b6cb0")
    ax.bar(x, mf1s, w, label="Macro-F1 (%)", color="#2f855a")
    ax.bar(x + w, wf1s, w, label="Weighted-F1 (%)", color="#b7791f")
    for idx in range(len(exp_ids)):
        ax.text(x[idx] - w, accs[idx] + 0.3, f"{accs[idx]:.1f}", ha="center", fontsize=7.5)
        ax.text(x[idx], mf1s[idx] + 0.3, f"{mf1s[idx]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_ids)
    ax.set_ylim(max(0, min(mf1s) - 6), 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Phase 4 Validation Performance Comparison (n = 2,001)", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "experiment_metrics_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Training & validation loss curves across all experiments.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    palette = ["#1a202c", "#2b6cb0", "#2f855a", "#dd6b20", "#805ad5", "#c53030"]
    for idx, entry in enumerate(entries):
        color = palette[idx % len(palette)]
        eps = [h["epoch"] for h in entry["history"]]
        tr_l = [h["train_loss"] for h in entry["history"]]
        vl_l = [h["val_loss"] for h in entry["history"]]
        style = "--" if entry["exp_id"] == "EXP-001" else "-"
        axes[0].plot(eps, tr_l, marker="o", linestyle=style, color=color, label=entry["exp_id"])
        axes[1].plot(eps, vl_l, marker="s", linestyle=style, color=color, label=entry["exp_id"])
    axes[0].set_title("Training Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Validation Loss (Unweighted CE) per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Training & Validation Loss Trajectories Across Experiments", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "experiment_loss_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Baseline vs Best Top-20 error intents confusion matrix comparison.
    off_b = cm_baseline.copy()
    np.fill_diagonal(off_b, 0)
    err_scores = off_b.sum(axis=1) + off_b.sum(axis=0)
    top_n = min(15, len(label_names))
    top_idx = np.argsort(-err_scores)[:top_n]
    sub_labels = [label_names[int(i)] for i in top_idx]
    sub_base = cm_baseline[np.ix_(top_idx, top_idx)]
    sub_best = cm_best[np.ix_(top_idx, top_idx)]
    vmax = max(int(sub_base.max()), int(sub_best.max()), 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), constrained_layout=True)
    for ax, mat, title in zip(
        axes,
        [sub_base, sub_best],
        [
            f"Baseline {baseline_entry['exp_id']} "
            f"(errors={baseline_entry['metrics']['num_errors']})",
            f"Selected {best_entry['exp_id']} (errors={best_entry['metrics']['num_errors']})",
        ],
        strict=True,
    ):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_xticks(np.arange(top_n))
        ax.set_yticks(np.arange(top_n))
        ax.set_xticklabels(sub_labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(sub_labels, fontsize=7.5)
        for i in range(top_n):
            for j in range(top_n):
                val = int(mat[i, j])
                if val > 0:
                    ax.text(j, i, str(val), ha="center", va="center", fontsize=6.5, color="#1a202c")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02, label="Sample count")
    fig.suptitle("Baseline vs Selected Model — Top-15 Baseline Error Intents", fontsize=12)
    p3 = out_dir / "baseline_vs_best_confusion.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Per-intent F1 delta (Best - Baseline) for the 15 most-changed intents.
    base_f1 = {item["label_name"]: float(item["f1"]) for item in baseline_entry["per_intent"]}
    best_f1 = {item["label_name"]: float(item["f1"]) for item in best_entry["per_intent"]}
    deltas = sorted(
        ((name, best_f1[name] - base_f1[name], base_f1[name], best_f1[name]) for name in base_f1),
        key=lambda t: (-abs(t[1]), t[0]),
    )[:18]
    deltas.sort(key=lambda t: t[1])
    d_labels = [f"{n} (tr={train_class_counts.get(n, 0)})" for n, _, _, _ in deltas]
    d_vals = [d for _, d, _, _ in deltas]
    d_colors = ["#2f855a" if d >= 0 else "#c53030" for d in d_vals]

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    y_pos = np.arange(len(d_labels))
    ax.barh(y_pos, d_vals, color=d_colors, height=0.7)
    ax.axvline(0.0, color="#1a202c", linewidth=1.0)
    for y, (_, d, b0, b1) in zip(y_pos, deltas, strict=True):
        offset = 0.015 if d >= 0 else -0.015
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, y, f"{d:+.2f} ({b0:.2f}->{b1:.2f})", va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(d_labels, fontsize=8.5)
    ax.set_xlim(min(d_vals) - 0.25, max(d_vals) + 0.30)
    ax.set_xlabel(f"F1 Change ({best_entry['exp_id']} minus {baseline_entry['exp_id']})")
    ax.set_title("Per-Intent F1 Change (Top-18 Largest Shifts vs Baseline)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "per_intent_f1_delta.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Calibration (reliability) & Risk-Coverage comparison across experiments.
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].plot([0, 1], [0, 1], "--", color="#718096", label="Perfect")
    for idx, entry in enumerate(entries):
        eid = entry["exp_id"]
        if eid not in probs_by_exp:
            continue
        probs = probs_by_exp[eid]
        preds = np.argmax(probs, axis=1)
        confs = probs[np.arange(len(y_true)), preds]
        corr = preds == y_true
        color = palette[idx % len(palette)]
        ece_info = compute_ece_bins(confs, corr, n_bins=10)
        xs = [b["mean_confidence"] for b in ece_info["bins"] if b["count"] >= 5]
        ys = [b["accuracy"] for b in ece_info["bins"] if b["count"] >= 5]
        axes[0].plot(xs, ys, marker="o", color=color, label=f"{eid} (ECE={ece_info['ece']:.3f})")
        rc = compute_risk_coverage(confs, corr)
        axes[1].plot(
            rc["coverages"], rc["risks"], color=color, label=f"{eid} (AURC={rc['aurc']:.4f})"
        )
    axes[0].set_title("Reliability Curves (10 bins, bins with n >= 5)")
    axes[0].set_xlabel("Mean Confidence")
    axes[0].set_ylabel("Observed Accuracy")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Risk-Coverage Curves")
    axes[1].set_xlabel("Coverage")
    axes[1].set_ylabel("Selective Risk (Error Rate)")
    axes[1].set_xlim(0, 1.02)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Calibration & Selective Prediction Comparison Across Experiments", fontsize=12)
    fig.tight_layout()
    p5 = out_dir / "calibration_and_risk_coverage_comparison.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5.name)

    # 6. Training efficiency (duration, peak VRAM, ECE bar).
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(exp_ids, durs, color="#2b6cb0")
    axes[0].set_title("Training Duration (s)")
    axes[0].set_ylabel("Seconds")
    for i, v in enumerate(durs):
        axes[0].text(i, v + 5, f"{v:.0f}s", ha="center", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(exp_ids, vrams, color="#805ad5")
    axes[1].set_title("Peak VRAM Allocated (MiB)")
    axes[1].set_ylabel("MiB (RTX 4050: 6,140)")
    for i, v in enumerate(vrams):
        axes[1].text(i, v + 25, f"{v:.0f}", ha="center", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(exp_ids, eces, color="#c53030")
    axes[2].set_title("ECE (15 bins, lower is better)")
    axes[2].set_ylabel("ECE")
    for i, v in enumerate(eces):
        axes[2].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Efficiency & Calibration Summary Across Experiments", fontsize=12)
    fig.tight_layout()
    p6 = out_dir / "efficiency_comparison.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6.name)

    return saved
