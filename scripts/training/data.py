"""Data loading, test-set isolation guard, tokenization, and dynamic padding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader, Dataset


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _guard_against_test_file(filename: str) -> None:
    """Prevent accidental loading of the official test split during training/tuning."""
    lowered = Path(filename).name.lower()
    if "test" in lowered:
        raise ValueError(
            f"Refusing to load '{filename}' during baseline training. "
            "The official test split is reserved strictly for final evaluation."
        )


def load_label_map(label_map_path: Path) -> tuple[dict[int, str], dict[str, int]]:
    """Load and validate ``id2label`` and ``label2id`` mappings from JSON."""
    payload = json.loads(label_map_path.read_text(encoding="utf-8"))
    raw_id2label = payload["id2label"]
    raw_label2id = payload["label2id"]
    num_classes = int(payload["num_classes"])

    id2label = {int(k): str(v) for k, v in raw_id2label.items()}
    label2id = {str(k): int(v) for k, v in raw_label2id.items()}

    if len(id2label) != num_classes or len(label2id) != num_classes:
        raise ValueError(
            f"Label map count mismatch: num_classes={num_classes}, "
            f"id2label={len(id2label)}, label2id={len(label2id)}"
        )
    if set(id2label.keys()) != set(range(num_classes)):
        raise ValueError("id2label keys must form contiguous integers 0..num_classes-1.")
    for idx, name in id2label.items():
        if label2id.get(name) != idx:
            raise ValueError(f"Inconsistent label mapping for index {idx}: '{name}'.")

    return id2label, label2id


def load_train_val_records(
    splits_dir: Path,
    *,
    train_file: str = "train.jsonl",
    val_file: str = "val.jsonl",
    label_map_file: str = "label_map.json",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, str], dict[str, int]]:
    """Load train and validation JSONL records plus verified label maps."""
    _guard_against_test_file(train_file)
    _guard_against_test_file(val_file)

    train_path = splits_dir / train_file
    val_path = splits_dir / val_file
    label_map_path = splits_dir / label_map_file

    for path in (train_path, val_path, label_map_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required split file missing: {path}. Run 'python scripts/prepare_data.py' first."
            )

    id2label, label2id = load_label_map(label_map_path)
    train_rows = _read_jsonl(train_path)
    val_rows = _read_jsonl(val_path)

    if not train_rows or not val_rows:
        raise ValueError("Train and validation splits must both be non-empty.")

    return train_rows, val_rows, id2label, label2id


class IntentDataset(Dataset):
    """Lightweight pre-tokenized dataset returning variable-length tensors for dynamic padding."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {key: vals[idx] for key, vals in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def tokenize_records(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 128,
) -> IntentDataset:
    """Tokenize text records without padding so the collator applies dynamic batch padding."""
    texts = [row["text"] for row in records]
    labels = [int(row["label"]) for row in records]
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return IntentDataset(encodings=encodings, labels=labels)


def build_dataloaders(
    train_dataset: IntentDataset,
    val_dataset: IntentDataset,
    tokenizer: Any,
    *,
    train_batch_size: int = 16,
    eval_batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create deterministic train/val DataLoaders using dynamic batch padding."""
    import torch
    from transformers import DataCollatorWithPadding

    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader
