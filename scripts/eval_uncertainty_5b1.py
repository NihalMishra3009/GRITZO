"""Milestone 5B.1 runner: evaluate uncertainty signals on calibrated EXP-005 logits.

Uses ONLY cached validation logits (``outputs/phase5a/calibration/val_logits.npy``)
and ``configs/calibration_exp005.json``. Never accesses ``test.jsonl`` or modifies
model weights. Saves results and plots under ``outputs/phase5b/m1_signals/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration import softmax_with_temperature  # noqa: E402
from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from error_analysis.calibration import compute_risk_coverage  # noqa: E402
from training.data import load_train_val_records  # noqa: E402
from uncertainty import (  # noqa: E402
    SIGNAL_DIRECTIONS,
    compute_all_uncertainty_signals,
    evaluate_signal_combinations,
)

CAL_PARAMS_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"
DEFAULT_CONFIG = SCRIPT_DIR.parent / "configs" / "baseline_distilbert.json"


def _save_plots(
    *,
    out_dir: Path,
    all_signals: dict[str, np.ndarray],
    is_error: np.ndarray,
    metrics: dict[str, dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    out_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#2b6cb0", "#2f855a", "#dd6b20", "#805ad5", "#1a202c", "#c53030", "#319795"]
    display_names = {
        "msp_uncertainty": "1 - Cal. Max Prob",
        "margin_uncertainty": "1 - Top1/Top2 Margin",
        "normalized_entropy": "Norm. Entropy",
        "energy": "Energy (T_final)",
        "combo_avg_msp_margin": "Avg(MSP, Margin)",
        "combo_lr_msp_energy_oof": "LR(MSP+Energy, OOF)",
        "combo_lr_all4_oof": "LR(All 4, OOF)",
    }

    # 1. ROC, PR, and Risk-Coverage curves across all signals and combinations.
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    for idx, (name, scores) in enumerate(all_signals.items()):
        color = palette[idx % len(palette)]
        m = metrics[name]
        lbl = display_names.get(name, name)
        ls = "--" if name.startswith("combo_") else "-"

        fpr, tpr, _ = roc_curve(is_error, scores)
        axes[0].plot(fpr, tpr, linestyle=ls, color=color, label=f"{lbl} ({m['auroc']:.3f})")

        prec, rec, _ = precision_recall_curve(is_error, scores)
        axes[1].plot(rec, prec, linestyle=ls, color=color, label=f"{lbl} ({m['auprc']:.3f})")

        rc = compute_risk_coverage(-scores, is_error == 0)
        axes[2].plot(
            rc["coverages"],
            rc["risks"],
            linestyle=ls,
            color=color,
            label=f"{lbl} ({m['aurc']:.4f})",
        )

    axes[0].plot([0, 1], [0, 1], ":", color="#a0aec0")
    axes[0].set_title("ROC Curves — Error Detection (AUROC)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.2, loc="lower right")
    axes[0].grid(alpha=0.25)

    base_prev = float(is_error.mean())
    axes[1].axhline(base_prev, linestyle=":", color="#a0aec0")
    axes[1].set_title("PR Curves — Error Detection (AUPRC)")
    axes[1].set_xlabel("Recall (Errors Flagged)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.2, loc="upper right")
    axes[1].grid(alpha=0.25)

    axes[2].set_title("Risk-Coverage Curves (AURC)")
    axes[2].set_xlabel("Coverage (Auto-Routed Fraction)")
    axes[2].set_ylabel("Selective Risk (Error Rate)")
    axes[2].legend(fontsize=7.2, loc="upper left")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Phase 5B.1 — Uncertainty Signal Comparison (Validation, n = 2,001)", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "signal_comparison_curves.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Correct vs incorrect density distributions for the 4 base signals.
    base_keys = ("msp_uncertainty", "margin_uncertainty", "normalized_entropy", "energy")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, key in zip(axes.ravel(), base_keys, strict=True):
        scores = all_signals[key]
        lo, hi = float(np.min(scores)), float(np.max(scores))
        bins = np.linspace(lo, hi, 26)
        ax.hist(
            scores[is_error == 0],
            bins=bins,
            alpha=0.65,
            color="#2f855a",
            density=True,
            label=f"Correct (med={np.median(scores[is_error == 0]):.3f})",
        )
        ax.hist(
            scores[is_error == 1],
            bins=bins,
            alpha=0.65,
            color="#c53030",
            density=True,
            label=f"Incorrect (med={np.median(scores[is_error == 1]):.3f})",
        )
        ax.set_title(f"{display_names[key]} (AUROC={metrics[key]['auroc']:.3f})", fontsize=10)
        ax.set_xlabel("Uncertainty Score (higher = more uncertain)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Base Uncertainty Signal Distributions — Correct vs Incorrect", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "signal_distributions.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    return [p1.name, p2.name]


def main() -> int:
    load_workspace_env()
    paths = get_storage_paths()
    base_cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cal_params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
    temperature = float(cal_params["temperature_final"])

    splits_dir = paths["INTENTFIT_DATA_DIR"] / base_cfg["splits_subdir"]
    logits_path = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5a" / "calibration" / "val_logits.npy"
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5b" / "m1_signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_rows, _, _ = load_train_val_records(
        splits_dir,
        train_file=base_cfg["train_file"],
        val_file=base_cfg["val_file"],
        label_map_file=base_cfg["label_map_file"],
    )
    y_true = np.array([int(r["label"]) for r in val_rows], dtype=int)
    logits = np.load(logits_path)
    probs_cal = softmax_with_temperature(logits, temperature)
    y_pred = np.argmax(probs_cal, axis=1)
    is_error = (y_pred != y_true).astype(int)

    signals = compute_all_uncertainty_signals(logits, probs_cal, temperature=temperature)
    combos, metrics = evaluate_signal_combinations(signals, is_error, n_splits=5, seed=42)
    all_signals = {**signals, **combos}

    plots = _save_plots(
        out_dir=out_dir, all_signals=all_signals, is_error=is_error, metrics=metrics
    )

    payload = {
        "model": cal_params["selected_experiment_id"],
        "temperature_used": temperature,
        "positive_class": "misclassification (pred != y_true)",
        "val_rows": int(len(val_rows)),
        "error_count": int(is_error.sum()),
        "error_prevalence": round(float(is_error.mean()), 4),
        "score_directions": SIGNAL_DIRECTIONS,
        "combination_protocol": (
            "Stratified 5-fold cross-fitting (seed=42) with StandardScaler + "
            "LogisticRegression fit strictly inside each fold."
        ),
        "validation_reuse_limitation": (
            "val.jsonl was previously used for EXP-005 model selection (Phase 4) and "
            "CAL-001 temperature fitting (Phase 5A). Results remain subject to mild "
            "selection bias until final blind test.jsonl evaluation."
        ),
        "test_set_accessed": False,
        "metrics": metrics,
        "plots": plots,
    }
    summary_path = out_dir / "uncertainty_signals_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"Phase 5B.1 complete | n={len(val_rows)} | errors={int(is_error.sum())} "
        f"({100 * is_error.mean():.2f}%) | T={temperature:.4f}"
    )
    ranked = sorted(metrics.items(), key=lambda kv: (-kv[1]["auroc"], kv[1]["aurc"]))
    for name, m in ranked:
        print(
            f"  {name:<26} AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | "
            f"AURC={m['aurc']:.6f} | risk@80={m['risk_at_coverage']['80pct']:.4f} | "
            f"risk@90={m['risk_at_coverage']['90pct']:.4f}"
        )
    print(f"Saved: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
