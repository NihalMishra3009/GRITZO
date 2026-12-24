"""Classification evaluation metrics, confusion analysis, and prediction export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def top_confusion_pairs(
    confusion_matrix: Any,
    label_names: list[str],
    *,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Return the most frequent off-diagonal (true -> predicted) confusion pairs."""
    pairs: list[dict[str, Any]] = []
    n_cls = len(label_names)
    for i in range(n_cls):
        for j in range(n_cls):
            if i == j:
                continue
            count = int(confusion_matrix[i, j])
            if count > 0:
                pairs.append(
                    {
                        "true_label": label_names[i],
                        "predicted_label": label_names[j],
                        "count": count,
                    }
                )
    pairs.sort(key=lambda item: (-item["count"], item["true_label"], item["predicted_label"]))
    return pairs[:top_k]


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """Compute aggregate metrics, per-intent breakdown, and confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
    )

    label_ids = list(range(len(label_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0)
    )
    macro_p = float(
        precision_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
    )
    macro_r = float(
        recall_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
    )
    weighted_p = float(
        precision_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0)
    )
    weighted_r = float(
        recall_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0)
    )

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    per_intent = [
        {
            "label_id": idx,
            "label_name": name,
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }
        for idx, name in enumerate(label_names)
    ]

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    aggregate = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "weighted_precision": round(weighted_p, 4),
        "weighted_recall": round(weighted_r, 4),
        "total_samples": len(y_true),
        "num_errors": sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != p),
    }
    return aggregate, per_intent, cm


def save_predictions(
    output_path: Path,
    records: list[dict[str, Any]],
    y_pred: list[int],
    confidences: list[float],
    top3_indices: list[list[int]],
    top3_probs: list[list[float]],
    id2label: dict[int, str],
) -> None:
    """Persist validation predictions, top-1 confidence, and top-3 candidates as JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row, pred_id, conf, t3_ids, t3_probs in zip(
            records, y_pred, confidences, top3_indices, top3_probs, strict=True
        ):
            true_id = int(row["label"])
            item = {
                "source_index": row["source_index"],
                "text": row["text"],
                "true_label": true_id,
                "true_label_name": id2label[true_id],
                "predicted_label": int(pred_id),
                "predicted_label_name": id2label[int(pred_id)],
                "correct": int(pred_id) == true_id,
                "confidence": round(float(conf), 6),
                "top3": [
                    {
                        "label": int(lbl_id),
                        "label_name": id2label[int(lbl_id)],
                        "probability": round(float(prob), 6),
                    }
                    for lbl_id, prob in zip(t3_ids, t3_probs, strict=True)
                ],
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
