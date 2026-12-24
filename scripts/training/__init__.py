"""Modular supervised fine-tuning and evaluation utilities for IntentFit."""

from .data import (
    IntentDataset,
    build_dataloaders,
    load_label_map,
    load_train_val_records,
    tokenize_records,
)
from .metrics import (
    compute_classification_metrics,
    save_predictions,
    top_confusion_pairs,
)
from .plotting import save_training_plots
from .trainer import (
    ResourceSnapshot,
    evaluate_model,
    save_best_checkpoint,
    seed_everything,
    snapshot_resources,
    train_baseline,
)

__all__ = [
    "IntentDataset",
    "ResourceSnapshot",
    "build_dataloaders",
    "compute_classification_metrics",
    "evaluate_model",
    "load_label_map",
    "load_train_val_records",
    "save_best_checkpoint",
    "save_predictions",
    "save_training_plots",
    "seed_everything",
    "snapshot_resources",
    "tokenize_records",
    "top_confusion_pairs",
    "train_baseline",
]
