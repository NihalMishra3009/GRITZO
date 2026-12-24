"""Data quality, duplicate detection, and summary helpers for EDA."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from a UTF-8 file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def normalize_ws_lower(text: str) -> str:
    """Lowercase text and collapse consecutive whitespace."""
    return _WS_RE.sub(" ", text.strip().lower())


def normalize_nopunct(text: str) -> str:
    """Lowercase text, replace punctuation with spaces, and collapse whitespace."""
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", text.lower())).strip()


def percentile_summary(values: list[int] | list[float]) -> dict[str, float]:
    """Return standard percentiles, mean, and population std for numeric values."""
    import numpy as np

    arr = np.asarray(values, dtype=float)
    pcts = (0, 5, 25, 50, 75, 90, 95, 99, 100)
    summary = {f"p{p}": round(float(np.percentile(arr, p)), 2) for p in pcts}
    summary["mean"] = round(float(arr.mean()), 2)
    summary["std"] = round(float(arr.std(ddof=0)), 2)
    return summary


def _duplicate_stats(
    all_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    norm_fn: Callable[[str], str],
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        groups[norm_fn(row["text"])].append(row)

    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    extra_rows = sum(len(v) - 1 for v in dup_groups.values())
    conflicts = {k: v for k, v in dup_groups.items() if len({item["label_name"] for item in v}) > 1}

    conflict_examples = [
        {
            "normalized_text": k,
            "occurrences": [
                {
                    "source_index": item["source_index"],
                    "label_name": item["label_name"],
                    "text": item["text"],
                }
                for item in v
            ],
        }
        for k, v in sorted(conflicts.items(), key=lambda kv: -len(kv[1]))
    ]
    top_duplicates = [
        {
            "normalized_text": k,
            "count": len(v),
            "labels": sorted({item["label_name"] for item in v}),
            "sample_texts": sorted({item["text"] for item in v}),
        }
        for k, v in sorted(dup_groups.items(), key=lambda kv: -len(kv[1]))[:10]
    ]

    train_keys = {norm_fn(row["text"]) for row in train_rows}
    val_keys = {norm_fn(row["text"]) for row in val_rows}
    shared_keys = train_keys & val_keys
    val_overlap_rows = sum(1 for row in val_rows if norm_fn(row["text"]) in train_keys)
    val_overlap_pct = round(100.0 * val_overlap_rows / len(val_rows), 2) if val_rows else 0.0

    return {
        "unique_texts": len(groups),
        "duplicate_groups": len(dup_groups),
        "extra_duplicate_rows": extra_rows,
        "conflicting_label_groups": len(conflicts),
        "conflicting_label_examples": conflict_examples,
        "top_duplicate_examples": top_duplicates,
        "cross_split_shared_unique_texts": len(shared_keys),
        "val_rows_overlapping_train": val_overlap_rows,
        "val_overlap_pct": val_overlap_pct,
    }


def analyze_quality_and_duplicates(
    all_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check missing/empty values, duplicate groups, label conflicts, and split overlap."""
    missing_text = sum(1 for r in all_rows if r.get("text") is None)
    empty_text = sum(1 for r in all_rows if isinstance(r.get("text"), str) and r["text"] == "")
    ws_only_text = sum(
        1
        for r in all_rows
        if isinstance(r.get("text"), str) and r["text"] != "" and not r["text"].strip()
    )
    missing_label = sum(
        1 for r in all_rows if r.get("label") is None or r.get("label_name") is None
    )

    return {
        "missing_text": missing_text,
        "empty_text": empty_text,
        "whitespace_only_text": ws_only_text,
        "missing_label": missing_label,
        "exact": _duplicate_stats(all_rows, train_rows, val_rows, lambda s: s),
        "normalized_lower_ws": _duplicate_stats(all_rows, train_rows, val_rows, normalize_ws_lower),
        "normalized_nopunct": _duplicate_stats(all_rows, train_rows, val_rows, normalize_nopunct),
    }


def select_representative_examples(
    rows: list[dict[str, Any]],
    label_names: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Select deterministic short, median, and long examples for each intent."""
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row["label_name"]].append(row)

    reps: dict[str, list[dict[str, Any]]] = {}
    for name in label_names:
        items = sorted(by_label[name], key=lambda x: (len(x["text"]), x["source_index"]))
        if not items:
            reps[name] = []
            continue
        count = len(items)
        idxs = sorted({0, count // 2, count - 1})
        roles = ("short", "median", "long")
        reps[name] = [
            {
                "role": role,
                "source_index": items[i]["source_index"],
                "text": items[i]["text"],
            }
            for role, i in zip(roles, idxs, strict=False)
        ]
    return reps
