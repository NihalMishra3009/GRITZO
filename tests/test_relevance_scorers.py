"""Unit tests for Phase 5E semantic relevance scorers and probe integrity."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from relevance import (  # noqa: E402
    TfidfRelevanceScorer,
    domain_centroid_similarity,
    fit_domain_centroid,
    fit_intent_prototypes,
    knn_mean_similarity,
    l2_normalize,
    oos_score_from_similarity,
    prototype_max_similarity,
    prototype_predicted_similarity,
)

EXPECTED_CATEGORIES = {
    "unrelated_everyday",
    "banking_word_unrelated",
    "unsupported_financial",
    "short_insufficient",
    "legit_short_banking",
    "informal_typo_abbrev",
    "ambiguous_or_multi",
    "clear_supported_banking",
}


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_l2_normalize_handles_zero_vector() -> None:
    arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = l2_normalize(arr)
    assert np.isclose(np.linalg.norm(out[0]), 1.0)
    assert np.allclose(out[1], [0.0, 0.0])
    assert np.isclose(np.linalg.norm(l2_normalize(np.array([0.0, 5.0]))), 1.0)


def test_prototypes_and_domain_centroid() -> None:
    train_embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
        ],
        dtype=np.float32,
    )
    train_labels = np.array([0, 0, 1, 1], dtype=np.int64)
    protos = fit_intent_prototypes(train_embs, train_labels, num_classes=2)
    assert protos.shape == (2, 3)

    queries = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    max_sim = prototype_max_similarity(queries, protos)
    pred_sim = prototype_predicted_similarity(queries, protos, np.array([1, 0]))
    assert max_sim[0] > 0.99
    assert np.isclose(max_sim[1], 0.0, atol=1e-6)
    assert pred_sim[0] < max_sim[0]

    centroid = fit_domain_centroid(train_embs)
    dom_sim = domain_centroid_similarity(queries, centroid)
    assert dom_sim[0] > 0.6
    assert np.isclose(dom_sim[1], 0.0, atol=1e-6)
    assert oos_score_from_similarity(max_sim)[1] > oos_score_from_similarity(max_sim)[0]


def test_knn_mean_similarity_chunked_matches_full() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(25, 16)).astype(np.float32)
    qry = rng.normal(size=(11, 16)).astype(np.float32)
    full_k5 = knn_mean_similarity(qry, ref, k=5, chunk_size=100)
    chunked_k5 = knn_mean_similarity(qry, ref, k=5, chunk_size=3)
    assert np.allclose(full_k5, chunked_k5, atol=1e-6)
    k1 = knn_mean_similarity(qry, ref, k=1)
    assert np.all(k1 >= full_k5 - 1e-6)

    with pytest.raises(ValueError, match="mismatch"):
        knn_mean_similarity(qry[:, :4], ref, k=1)


def test_tfidf_relevance_scorer_separates_in_domain() -> None:
    train_texts = [
        "how do i activate my new debit card",
        "my contactless payment is not working",
        "i forgot my app passcode and cannot sign in",
        "why was my card payment declined at the shop",
    ]
    scorer = TfidfRelevanceScorer()
    with pytest.raises(RuntimeError, match="fitted"):
        scorer.score_topk_mean(["hello"])
    scorer.fit(train_texts)
    scores = scorer.score_topk_mean(["activate my new card please", "banana soup recipe"], k=1)
    assert scores[0] > scores[1]
    assert scores[0] > 0.35
    assert scores[1] < 0.2


def test_phase5e_probes_schema_and_disjointness() -> None:
    dev_path = REPO_ROOT / "configs" / "probes_dev_5e.jsonl"
    eval_path = REPO_ROOT / "configs" / "probes_eval_5e.jsonl"
    label_map = json.loads((REPO_ROOT / "data" / "splits" / "label_map.json").read_text("utf-8"))
    valid_intents = set(label_map["label2id"].keys())

    dev_rows = _load_jsonl(dev_path)
    eval_rows = _load_jsonl(eval_path)
    assert len(eval_rows) == 96
    assert len(dev_rows) >= 32

    assert {r["category"] for r in dev_rows} == EXPECTED_CATEGORIES
    assert {r["category"] for r in eval_rows} == EXPECTED_CATEGORIES
    for cat in EXPECTED_CATEGORIES:
        assert sum(1 for r in eval_rows if r["category"] == cat) == 12

    assert all(r["source"] == "synthetic_eval_5e" for r in eval_rows)
    assert all(r["split"] == "eval" for r in eval_rows)
    assert any(r["source"] == "manual_regression" for r in dev_rows)

    for row in dev_rows + eval_rows:
        intent = row.get("expected_intent")
        if intent is not None:
            assert intent in valid_intents, f"Invalid intent: {intent}"

    eval_texts = {_norm_text(r["text"]) for r in eval_rows}
    assert len(eval_texts) == len(eval_rows), "Duplicate text inside probes_eval_5e.jsonl"

    prior_files = [
        dev_path,
        REPO_ROOT / "configs" / "probes_dev_5b2.jsonl",
        REPO_ROOT / "configs" / "probes_eval_5b2.jsonl",
        REPO_ROOT / "data" / "splits" / "train.jsonl",
        REPO_ROOT / "data" / "splits" / "val.jsonl",
    ]
    for pfile in prior_files:
        if not pfile.exists():
            continue
        prior_texts = {_norm_text(r["text"]) for r in _load_jsonl(pfile)}
        overlap = eval_texts & prior_texts
        assert not overlap, f"Eval probe overlap with {pfile.name}: {overlap}"


def test_generate_phase5e_plots_smoke(tmp_path: Path) -> None:
    from relevance.plots import CATEGORY_ORDER, generate_phase5e_plots

    sig_entry = {
        "eval_oos_vs_id": {"auroc": 0.9},
        "eval_trap_vs_id": {"auroc": 0.85},
        "eval_oos_vs_val": {"auroc": 0.95},
    }
    results = {
        "signal_auroc": {"energy": sig_entry, "tfidf_k5": sig_entry},
        "policy_table_q02": [
            {
                "policy": "BASE (POLICY-BALANCED-980)",
                "eval_id_false_review_rate": 0.4167,
                "eval_oos_far": 0.0278,
            },
            {
                "policy": "BASE + tfidf_k5 (val q02)",
                "eval_id_false_review_rate": 0.4167,
                "eval_oos_far": 0.0,
            },
        ],
        "category_plot_policies": ["BASE (POLICY-BALANCED-980)"],
        "category_auto_rates": {
            "BASE (POLICY-BALANCED-980)": {c: 0.5 for c in CATEGORY_ORDER},
        },
    }
    outputs = generate_phase5e_plots(results, tmp_path)
    assert len(outputs) == 3
    assert all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in outputs)
