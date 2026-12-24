"""Unit tests for reproducible dataset splitting (scripts/prepare_data.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import prepare_data
import pytest


def _make_fake_dataset(
    train_texts: list[str],
    train_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
    train_names: list[str],
    test_names: list[str],
) -> dict[str, SimpleNamespace]:
    class FakeSplit:
        def __init__(self, texts: list[str], labels: list[int], names: list[str]) -> None:
            self._data = {"text": texts, "label": labels}
            self.features = {"label": SimpleNamespace(names=names)}
            self.column_names = ["text", "label"]

        def __getitem__(self, key: str):
            return self._data[key]

        def __len__(self) -> int:
            return len(self._data["text"])

    return {
        "train": FakeSplit(train_texts, train_labels, train_names),
        "test": FakeSplit(test_texts, test_labels, test_names),
    }


def test_prepare_splits_rejects_invalid_val_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        prepare_data.prepare_splits(val_size=1.0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        prepare_data.prepare_splits(val_size=0.0, output_dir=tmp_path)


def test_prepare_splits_is_deterministic_and_keeps_test_blind(tmp_path: Path, monkeypatch) -> None:
    train_texts = [f"query {i}" for i in range(40)]
    train_labels = [0] * 20 + [1] * 20
    test_texts = ["held out a", "held out b"]
    test_labels = [0, 1]
    fake_ds = _make_fake_dataset(
        train_texts,
        train_labels,
        test_texts,
        test_labels,
        ["intent_a", "intent_b"],
        ["intent_a", "intent_b"],
    )

    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: fake_ds)
    monkeypatch.setattr(prepare_data, "load_workspace_env", lambda: {})

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    prepare_data.prepare_splits(val_size=0.2, seed=42, output_dir=out_a)
    prepare_data.prepare_splits(val_size=0.2, seed=42, output_dir=out_b)

    manifest_a = json.loads((out_a / "split_manifest.json").read_text(encoding="utf-8"))
    manifest_b = json.loads((out_b / "split_manifest.json").read_text(encoding="utf-8"))

    # Byte-identical checksums across repeated runs.
    for fname in ("train.jsonl", "val.jsonl", "test.jsonl", "label_map.json"):
        assert manifest_a["files"][fname]["sha256"] == manifest_b["files"][fname]["sha256"]

    # Exact 80:20 stratified split and untouched test split.
    assert manifest_a["train_rows"] == 32
    assert manifest_a["val_rows"] == 8
    assert manifest_a["test_rows"] == 2
    assert manifest_a["train_class_counts"] == {"intent_a": 16, "intent_b": 16}
    assert manifest_a["val_class_counts"] == {"intent_a": 4, "intent_b": 4}
    assert "test_class_counts" not in manifest_a
    assert manifest_a["test_inspected_for_eda"] is False

    # Disjoint and exhaustive source indices over official train.
    train_ids = {
        json.loads(line)["source_index"]
        for line in (out_a / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    val_ids = {
        json.loads(line)["source_index"]
        for line in (out_a / "val.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(40))


def test_prepare_splits_raises_on_label_schema_mismatch(tmp_path: Path, monkeypatch) -> None:
    fake_ds = _make_fake_dataset(
        ["a", "b", "c", "d"],
        [0, 0, 1, 1],
        ["x"],
        [0],
        ["intent_a", "intent_b"],
        ["intent_b", "intent_a"],
    )
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: fake_ds)
    monkeypatch.setattr(prepare_data, "load_workspace_env", lambda: {})

    with pytest.raises(ValueError, match="schemas do not match"):
        prepare_data.prepare_splits(val_size=0.5, seed=42, output_dir=tmp_path)


def test_prepare_splits_raises_on_non_classlabel_feature(tmp_path: Path, monkeypatch) -> None:
    class BadSplit:
        features = {"label": object()}
        column_names = ["text", "label"]

    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda *args, **kwargs: {"train": BadSplit(), "test": BadSplit()},
    )
    monkeypatch.setattr(prepare_data, "load_workspace_env", lambda: {})

    with pytest.raises(TypeError, match="ClassLabel"):
        prepare_data.prepare_splits(val_size=0.2, seed=42, output_dir=tmp_path)
