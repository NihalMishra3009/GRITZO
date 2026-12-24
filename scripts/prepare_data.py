"""Prepare reproducible IntentFit train/validation splits from cached BANKING77.

Uses the locally cached ``PolyAI/banking77`` dataset in offline mode only.
Creates a stratified 80:20 split from the official ``train`` split with a fixed
random seed and preserves the official ``test`` split untouched for final
evaluation. Does not clean, deduplicate, or augment text.

Outputs (written under ``INTENTFIT_DATA_DIR/splits`` on E:, gitignored):
- ``train.jsonl``
- ``val.jsonl``
- ``test.jsonl`` (untouched copy of official test split)
- ``label_map.json`` (``id2label`` and ``label2id``)
- ``split_manifest.json`` (row counts, SHA-256 checksums, train/val counts)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Load workspace-specific E: storage paths BEFORE importing Hugging Face libs.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402

DATASET_ID = "PolyAI/banking77"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_records(
    split: Any, id2label: dict[int, str], indices: list[int]
) -> list[dict[str, Any]]:
    texts = split["text"]
    labels = split["label"]
    return [
        {
            "source_index": int(idx),
            "text": texts[idx],
            "label": int(labels[idx]),
            "label_name": id2label[int(labels[idx])],
        }
        for idx in indices
    ]


def prepare_splits(val_size: float = 0.2, seed: int = 42, output_dir: Path | None = None) -> Path:
    """Create reproducible train/val splits and preserve official test split."""
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"val_size must be strictly between 0 and 1, got {val_size}")

    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    from datasets import DownloadMode, load_dataset
    from sklearn.model_selection import StratifiedShuffleSplit

    paths = get_storage_paths()
    target_dir = output_dir or (paths["INTENTFIT_DATA_DIR"] / "splits")
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        ds = load_dataset(DATASET_ID, download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load cached dataset '{DATASET_ID}' offline. "
            "Run 'python scripts/fetch_base_resources.py' first."
        ) from exc

    if "train" not in ds or "test" not in ds:
        raise KeyError(f"Expected 'train' and 'test' splits, found: {list(ds.keys())}")

    train_split = ds["train"]
    test_split = ds["test"]

    train_label_feat = train_split.features["label"]
    test_label_feat = test_split.features["label"]
    if not hasattr(train_label_feat, "names") or not hasattr(test_label_feat, "names"):
        raise TypeError("Expected ClassLabel features with 'names' on train and test splits.")
    label_names: list[str] = list(train_label_feat.names)
    if not label_names:
        raise ValueError("Dataset label schema is empty.")
    if label_names != list(test_label_feat.names):
        raise ValueError("Train and test label schemas do not match.")

    id2label = {idx: name for idx, name in enumerate(label_names)}
    label2id = {name: idx for idx, name in enumerate(label_names)}

    train_labels = [int(x) for x in train_split["label"]]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx_arr, val_idx_arr = next(splitter.split(train_labels, train_labels))

    train_indices = sorted(int(i) for i in train_idx_arr)
    val_indices = sorted(int(i) for i in val_idx_arr)
    test_indices = list(range(len(test_split)))

    # Sanity check: disjoint and exhaustive over official train split.
    if set(train_indices) & set(val_indices):
        raise RuntimeError("Train and validation indices overlap.")
    if len(train_indices) + len(val_indices) != len(train_split):
        raise RuntimeError("Train and validation indices do not cover official train split.")

    train_records = _extract_records(train_split, id2label, train_indices)
    # Validation records are drawn strictly from the official train split.
    val_records = _extract_records(train_split, id2label, val_indices)
    test_records = _extract_records(test_split, id2label, test_indices)

    train_path = target_dir / "train.jsonl"
    val_path = target_dir / "val.jsonl"
    test_path = target_dir / "test.jsonl"
    label_map_path = target_dir / "label_map.json"
    manifest_path = target_dir / "split_manifest.json"

    _write_jsonl(train_path, train_records)
    _write_jsonl(val_path, val_records)
    _write_jsonl(test_path, test_records)

    label_map_path.write_text(
        json.dumps(
            {
                "num_classes": len(label_names),
                "id2label": {str(k): v for k, v in id2label.items()},
                "label2id": label2id,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Note: deliberately omit test class distribution from manifest so test stays blind.
    train_counts = Counter(r["label_name"] for r in train_records)
    val_counts = Counter(r["label_name"] for r in val_records)

    manifest = {
        "dataset_id": DATASET_ID,
        "split_strategy": "StratifiedShuffleSplit",
        "val_size": val_size,
        "seed": seed,
        "num_classes": len(label_names),
        "source_train_rows": len(train_split),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "test_rows": len(test_records),
        "columns": list(train_split.column_names),
        "text_modified": False,
        "deduplicated": False,
        "augmented": False,
        "test_inspected_for_eda": False,
        "files": {
            "train.jsonl": {"rows": len(train_records), "sha256": _sha256_file(train_path)},
            "val.jsonl": {"rows": len(val_records), "sha256": _sha256_file(val_path)},
            "test.jsonl": {"rows": len(test_records), "sha256": _sha256_file(test_path)},
            "label_map.json": {"sha256": _sha256_file(label_map_path)},
        },
        "train_class_counts": dict(sorted(train_counts.items())),
        "val_class_counts": dict(sorted(val_counts.items())),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return target_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Validation fraction of official train split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for split outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = prepare_splits(val_size=args.val_size, seed=args.seed, output_dir=args.output_dir)
    manifest = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    print(f"Splits written to: {out_dir}")
    print(
        f"  train.jsonl: {manifest['train_rows']} rows "
        f"(sha256={files['train.jsonl']['sha256'][:12]}...)"
    )
    print(
        f"  val.jsonl:   {manifest['val_rows']} rows "
        f"(sha256={files['val.jsonl']['sha256'][:12]}...)"
    )
    print(
        f"  test.jsonl:  {manifest['test_rows']} rows "
        f"(sha256={files['test.jsonl']['sha256'][:12]}..., preserved untouched)"
    )
    print(
        f"  num_classes: {manifest['num_classes']} | "
        f"seed={manifest['seed']} | val_size={manifest['val_size']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
