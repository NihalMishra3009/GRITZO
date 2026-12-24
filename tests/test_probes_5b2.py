"""Unit tests validating Milestone 5B.2 synthetic probes and OOS metric helpers."""

from __future__ import annotations

import json
from pathlib import Path

import eval_probes_5b2 as ep
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_probe_datasets_are_disjoint_valid_and_source_tagged() -> None:
    dev = ep.load_probes(REPO_ROOT / "configs" / "probes_dev_5b2.jsonl")
    ev = ep.load_probes(REPO_ROOT / "configs" / "probes_eval_5b2.jsonl")
    label_map = json.loads((REPO_ROOT / "data" / "splits" / "label_map.json").read_text("utf-8"))
    valid_labels = set(label_map["label2id"].keys())

    assert len(dev) == 24
    assert len(ev) == 90
    dev_texts = {r["text"].strip().lower() for r in dev}
    ev_texts = {r["text"].strip().lower() for r in ev}
    assert dev_texts.isdisjoint(ev_texts)

    for rows, split_name in ((dev, "dev"), (ev, "eval")):
        ids = {r["probe_id"] for r in rows}
        assert len(ids) == len(rows)
        for r in rows:
            assert r["split"] == split_name
            assert r["source"] == "synthetic_authored"
            assert r["category"] in ep.VALID_CATEGORIES
            if r.get("expected_intent") is not None:
                assert r["expected_intent"] in valid_labels
            if r.get("expected_intents") is not None:
                assert len(r["expected_intents"]) == 2
                for lbl in r["expected_intents"]:
                    assert lbl in valid_labels


def test_compute_binary_oos_metrics() -> None:
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    is_oos = np.array([1, 1, 0, 0])
    res = ep.compute_binary_oos_metrics(scores, is_oos)
    assert res["auroc"] == 1.0
    assert res["auprc"] == 1.0
    assert res["pos_count"] == 2
    assert res["neg_count"] == 2
