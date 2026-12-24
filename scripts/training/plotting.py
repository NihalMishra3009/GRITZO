"""Training curve and confusion matrix plots for Phase 2 baseline evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_training_plots(
    *,
    out_dir: Path,
    history: list[dict[str, Any]],
    confusion_matrix: Any,
    label_names: list[str],
) -> list[str]:
    """Generate loss/F1 curves plus full 77x77 and top-20 confused-intent matrices."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Training/validation loss and validation Macro-F1 / accuracy curves.
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]
    val_macro_f1 = [entry["val_metrics"]["macro_f1"] for entry in history]
    val_acc = [entry["val_metrics"]["accuracy"] for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss", color="#2b6cb0")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss", color="#c53030")
    axes[0].set_title("Cross-Entropy Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, val_macro_f1, marker="o", label="Val Macro-F1", color="#2f855a")
    axes[1].plot(epochs, val_acc, marker="s", label="Val Accuracy", color="#b7791f")
    axes[1].set_title("Validation Macro-F1 & Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle("DistilBERT Baseline — Training & Validation Curves (BANKING77)", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "training_curves.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Full 77x77 normalized confusion matrix.
    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        confusion_matrix,
        row_sums,
        out=np.zeros_like(confusion_matrix, dtype=float),
        where=row_sums != 0,
    )
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ticks = np.arange(len(label_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(label_names, rotation=90, fontsize=5.5)
    ax.set_yticklabels(label_names, fontsize=5.5)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title("Validation Confusion Matrix — Row-Normalized (All 77 Intents)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Recall proportion")
    fig.tight_layout()
    p2 = out_dir / "confusion_matrix_full.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Zoomed confusion matrix for the 20 intents with the most total errors.
    off_diag = confusion_matrix.copy()
    np.fill_diagonal(off_diag, 0)
    error_scores = off_diag.sum(axis=1) + off_diag.sum(axis=0)
    top_n = min(20, len(label_names))
    top_idx = np.argsort(-error_scores)[:top_n]
    sub_cm = confusion_matrix[np.ix_(top_idx, top_idx)]
    sub_labels = [label_names[int(i)] for i in top_idx]

    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(sub_cm, cmap="YlOrRd")
    ax.set_xticks(np.arange(top_n))
    ax.set_yticks(np.arange(top_n))
    ax.set_xticklabels(sub_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sub_labels, fontsize=8)
    for i in range(top_n):
        for j in range(top_n):
            val = int(sub_cm[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=6.5, color="#1a202c")
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title(f"Top-{top_n} Most-Confused Intents (Raw Validation Counts)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sample count")
    fig.tight_layout()
    p3 = out_dir / "confusion_matrix_top20.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    return saved
