"""Unit tests for Phase 2 baseline training utilities (scripts/training/)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from training import (
    compute_classification_metrics,
    load_label_map,
    load_train_val_records,
    save_best_checkpoint,
    save_predictions,
    top_confusion_pairs,
)


def test_load_label_map_validates_consistency(tmp_path: Path) -> None:
    lm_path = tmp_path / "label_map.json"
    lm_path.write_text(
        json.dumps(
            {
                "num_classes": 2,
                "id2label": {"0": "a", "1": "b"},
                "label2id": {"a": 0, "b": 1},
            }
        ),
        encoding="utf-8",
    )
    id2label, label2id = load_label_map(lm_path)
    assert id2label == {0: "a", 1: "b"}
    assert label2id == {"a": 0, "b": 1}

    lm_path.write_text(
        json.dumps(
            {
                "num_classes": 2,
                "id2label": {"0": "a", "1": "b"},
                "label2id": {"a": 1, "b": 0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent label mapping"):
        load_label_map(lm_path)


def test_load_train_val_records_blocks_test_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing to load"):
        load_train_val_records(tmp_path, train_file="test.jsonl", val_file="val.jsonl")
    with pytest.raises(ValueError, match="Refusing to load"):
        load_train_val_records(tmp_path, train_file="train.jsonl", val_file="official_test.jsonl")


def test_compute_classification_metrics_and_confusions() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    labels = ["card", "pin", "refund"]

    agg, per_intent, cm = compute_classification_metrics(y_true, y_pred, labels)

    assert agg["total_samples"] == 6
    assert agg["num_errors"] == 2
    assert agg["accuracy"] == round(4 / 6, 4)
    assert len(per_intent) == 3
    assert cm.shape == (3, 3)

    pairs = top_confusion_pairs(cm, labels, top_k=5)
    assert pairs == [
        {"true_label": "card", "predicted_label": "pin", "count": 1},
        {"true_label": "refund", "predicted_label": "card", "count": 1},
    ]


def test_save_predictions_writes_expected_jsonl_schema(tmp_path: Path) -> None:
    records = [
        {"source_index": 10, "text": "Where is my card?", "label": 0},
        {"source_index": 11, "text": "Pin blocked", "label": 1},
    ]
    out_path = tmp_path / "preds.jsonl"
    save_predictions(
        out_path,
        records,
        y_pred=[0, 0],
        confidences=[0.91, 0.55],
        top3_indices=[[0, 1], [0, 1]],
        top3_probs=[[0.91, 0.09], [0.55, 0.45]],
        id2label={0: "card_arrival", 1: "pin_blocked"},
    )

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["correct"] is True
    assert rows[1]["correct"] is False
    assert rows[1]["true_label_name"] == "pin_blocked"
    assert rows[1]["predicted_label_name"] == "card_arrival"
    assert rows[1]["top3"][0]["probability"] == 0.55


def test_save_best_checkpoint_keeps_only_single_best_dir(tmp_path: Path) -> None:
    class DummyModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_pretrained(self, out: Path, safe_serialization: bool = True) -> None:
            (out / "model.txt").write_text(self.tag, encoding="utf-8")

    class DummyTokenizer:
        def save_pretrained(self, out: Path) -> None:
            (out / "tokenizer.txt").write_text("tok", encoding="utf-8")

    save_best_checkpoint(
        model=DummyModel("epoch1"),
        tokenizer=DummyTokenizer(),
        checkpoint_root=tmp_path,
        metadata={"epoch": 1},
    )
    best_dir = save_best_checkpoint(
        model=DummyModel("epoch2"),
        tokenizer=DummyTokenizer(),
        checkpoint_root=tmp_path,
        metadata={"epoch": 2},
    )

    assert best_dir == tmp_path / "best"
    assert (best_dir / "model.txt").read_text(encoding="utf-8") == "epoch2"
    assert not (tmp_path / "best_tmp").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best"]


def test_baseline_config_is_valid_and_safe() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "baseline_distilbert.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["model_id"] == "distilbert/distilbert-base-uncased"
    assert cfg["num_labels"] == 77
    assert cfg["epochs"] == 3
    assert cfg["learning_rate"] == 2e-5
    assert cfg["train_batch_size"] == 16
    assert cfg["max_length"] == 128
    assert cfg["dynamic_padding"] is True
    assert cfg["fp16"] is True
    assert cfg["seed"] == 42
    assert cfg["save_total_limit"] == 1
    assert isinstance(np.zeros((2, 2)), np.ndarray)
