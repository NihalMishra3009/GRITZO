"""Error categorization, train-only reference statistics, and zero-F1 deep dives."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from eda.linguistic import CHAT_ABBREV_WORDS, DOMAIN_ACRONYMS, MISSING_APOSTROPHE_WORDS
from eda.quality import normalize_nopunct

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_CURRENCY_DIGIT_RE = re.compile(r"[£$€¥]|\d+")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")


def build_train_reference_stats(
    train_rows: list[dict[str, Any]],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute reference class counts, lexical centroids, and vocab strictly on train."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [row["text"] for row in train_rows]
    label_to_idx = {name: idx for idx, name in enumerate(label_names)}
    y = np.array([label_to_idx[row["label_name"]] for row in train_rows], dtype=int)

    class_counts = Counter(row["label_name"] for row in train_rows)
    counts_sorted = sorted(class_counts.values())
    tail_threshold = int(np.percentile(counts_sorted, 20)) if counts_sorted else 0

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    matrix = vec.fit_transform(texts)

    centroids = []
    for cls_idx in range(len(label_names)):
        mask = y == cls_idx
        if mask.any():
            centroid = np.asarray(matrix[mask].mean(axis=0))
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            centroids.append(centroid.ravel())
        else:
            centroids.append(np.zeros(matrix.shape[1], dtype=float))

    centroid_mat = np.vstack(centroids)
    sim_mat = cosine_similarity(centroid_mat)
    train_vocab = set(
        w.lower() for text in texts for w in _WORD_RE.findall(text) if w.isalpha() and len(w) >= 4
    )
    train_norm_texts = {normalize_nopunct(text) for text in texts}

    return {
        "train_class_counts": dict(class_counts),
        "tail_threshold_p20": tail_threshold,
        "centroid_sim_matrix": sim_mat,
        "label_to_idx": label_to_idx,
        "train_vocab": train_vocab,
        "train_norm_texts": train_norm_texts,
        "train_row_count": len(train_rows),
    }


def _linguistic_flags(text: str, train_vocab: set[str]) -> list[str]:
    stripped = text.strip()
    words = _WORD_RE.findall(stripped)
    lower_words = [w.lower() for w in words]
    flags: list[str] = []

    if len(words) <= 5:
        flags.append("very_short_query")
    if len(words) >= 25:
        flags.append("long_query")
    if any(w in MISSING_APOSTROPHE_WORDS for w in lower_words):
        flags.append("missing_apostrophe")
    if any(w in CHAT_ABBREV_WORDS for w in lower_words):
        flags.append("chat_abbreviation")
    if any(w in DOMAIN_ACRONYMS for w in lower_words):
        flags.append("domain_acronym")
    if _CURRENCY_DIGIT_RE.search(stripped):
        flags.append("digits_or_currency")
    if _NON_ASCII_RE.search(stripped):
        flags.append("non_ascii")
    if stripped and stripped == stripped.upper() and any(c.isalpha() for c in stripped):
        flags.append("all_uppercase")
    if any(w.isalpha() and len(w) >= 5 and w not in train_vocab for w in lower_words):
        flags.append("oov_or_possible_typo")
    return flags


def categorize_errors(
    val_rows: list[dict[str, Any]],
    probs: np.ndarray,
    id2label: dict[int, str],
    ref_stats: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate all incorrect validation predictions with confirmed evidence tags.

    Uses a transparent precedence rule for ``primary_category`` while keeping all
    observed tags in ``evidence_tags`` so overlapping causes are never hidden.
    """
    sim_mat = ref_stats["centroid_sim_matrix"]
    label_to_idx = ref_stats["label_to_idx"]
    train_counts = ref_stats["train_class_counts"]
    tail_thr = ref_stats["tail_threshold_p20"]
    train_vocab = ref_stats["train_vocab"]
    train_norm_texts = ref_stats["train_norm_texts"]

    error_records: list[dict[str, Any]] = []
    primary_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    true_in_top3 = 0

    for idx, row in enumerate(val_rows):
        true_id = int(row["label"])
        row_probs = probs[idx]
        order = np.argsort(-row_probs)
        pred_id = int(order[0])
        if pred_id == true_id:
            continue

        top1_p = float(row_probs[pred_id])
        top2_p = float(row_probs[int(order[1])])
        margin = top1_p - top2_p
        true_p = float(row_probs[true_id])
        true_rank = int(np.where(order == true_id)[0][0]) + 1
        if true_rank <= 3:
            true_in_top3 += 1

        true_name = id2label[true_id]
        pred_name = id2label[pred_id]
        pair_sim = float(sim_mat[label_to_idx[true_name], label_to_idx[pred_name]])
        true_tr_cnt = int(train_counts.get(true_name, 0))
        pred_tr_cnt = int(train_counts.get(pred_name, 0))
        ling_flags = _linguistic_flags(row["text"], train_vocab)

        tags: list[str] = []
        if pair_sim >= 0.40:
            tags.append("high_semantic_similarity")
        elif pair_sim >= 0.25:
            tags.append("moderate_semantic_similarity")
        if true_tr_cnt <= tail_thr:
            tags.append("true_class_low_support_tail")
        if pred_tr_cnt > true_tr_cnt * 1.3:
            tags.append("predicted_class_larger_support")
        if margin < 0.15 or top1_p < 0.45:
            tags.append("low_margin_or_ambiguous")
        if "oov_or_possible_typo" in ling_flags:
            tags.append("oov_or_possible_typo")
        if any(
            f in ling_flags
            for f in (
                "very_short_query",
                "missing_apostrophe",
                "chat_abbreviation",
                "all_uppercase",
            )
        ):
            tags.append("informal_or_short_phrasing")
        if normalize_nopunct(row["text"]) in train_norm_texts:
            tags.append("near_duplicate_in_train")

        # Deterministic primary bucket for summary breakdown.
        if true_tr_cnt <= tail_thr and pred_tr_cnt > true_tr_cnt:
            primary = "class_imbalance_tail_collapse"
        elif pair_sim >= 0.40:
            primary = "semantic_similarity_overlap"
        elif margin < 0.15 or top1_p < 0.45:
            primary = "low_margin_ambiguity"
        elif "oov_or_possible_typo" in ling_flags or "informal_or_short_phrasing" in tags:
            primary = "linguistic_variation_or_short"
        else:
            primary = "underfitting_or_other"

        primary_counts[primary] += 1
        tag_counts.update(tags)

        error_records.append(
            {
                "source_index": row["source_index"],
                "text": row["text"],
                "true_label": true_id,
                "true_label_name": true_name,
                "predicted_label": pred_id,
                "predicted_label_name": pred_name,
                "confidence": round(top1_p, 6),
                "top2_confidence": round(top2_p, 6),
                "margin": round(margin, 6),
                "true_class_prob": round(true_p, 6),
                "true_class_rank": true_rank,
                "pair_tfidf_cosine_sim_train": round(pair_sim, 4),
                "true_train_support": true_tr_cnt,
                "pred_train_support": pred_tr_cnt,
                "linguistic_flags": ling_flags,
                "evidence_tags": tags,
                "primary_category": primary,
                "top3": [
                    {
                        "label": int(cid),
                        "label_name": id2label[int(cid)],
                        "probability": round(float(row_probs[cid]), 6),
                    }
                    for cid in order[:3]
                ],
            }
        )

    total_errors = len(error_records)
    high_conf_sorted = sorted(error_records, key=lambda item: -item["confidence"])
    summary = {
        "total_errors": total_errors,
        "true_label_in_top3_count": true_in_top3,
        "true_label_in_top3_pct": (
            round(100.0 * true_in_top3 / total_errors, 2) if total_errors else 0.0
        ),
        "primary_category_counts": dict(primary_counts.most_common()),
        "evidence_tag_counts": dict(tag_counts.most_common()),
        "high_confidence_error_counts": {
            f"ge_{thr:.2f}": sum(1 for e in error_records if e["confidence"] >= thr)
            for thr in (0.50, 0.60, 0.70, 0.80, 0.90)
        },
        "top_15_highest_confidence_errors": high_conf_sorted[:15],
    }
    return error_records, summary


def analyze_zero_f1_classes(
    val_rows: list[dict[str, Any]],
    probs: np.ndarray,
    id2label: dict[int, str],
    per_intent_metrics: list[dict[str, Any]],
    ref_stats: dict[str, Any],
) -> dict[str, Any]:
    """Extract every validation row and probability rank for intents with F1 == 0."""
    zero_intents = [item for item in per_intent_metrics if float(item["f1"]) == 0.0]
    sim_mat = ref_stats["centroid_sim_matrix"]
    label_to_idx = ref_stats["label_to_idx"]
    train_counts = ref_stats["train_class_counts"]

    details: dict[str, Any] = {}
    for item in zero_intents:
        cls_id = int(item["label_id"])
        cls_name = item["label_name"]
        pred_counts: Counter[str] = Counter()
        rows_out: list[dict[str, Any]] = []
        true_probs: list[float] = []
        ranks: list[int] = []

        for idx, row in enumerate(val_rows):
            if int(row["label"]) != cls_id:
                continue
            rp = probs[idx]
            order = np.argsort(-rp)
            pred_id = int(order[0])
            pred_name = id2label[pred_id]
            pred_counts[pred_name] += 1
            rank = int(np.where(order == cls_id)[0][0]) + 1
            true_p = float(rp[cls_id])
            true_probs.append(true_p)
            ranks.append(rank)
            pair_sim = float(sim_mat[label_to_idx[cls_name], label_to_idx[pred_name]])
            rows_out.append(
                {
                    "source_index": row["source_index"],
                    "text": row["text"],
                    "predicted_label_name": pred_name,
                    "predicted_prob": round(float(rp[pred_id]), 4),
                    "true_class_prob": round(true_p, 4),
                    "true_class_rank": rank,
                    "pair_tfidf_sim_train": round(pair_sim, 4),
                    "top3": [
                        {"label_name": id2label[int(c)], "prob": round(float(rp[c]), 4)}
                        for c in order[:3]
                    ],
                }
            )

        # Find nearest neighbor intent in train TF-IDF space.
        cls_idx = label_to_idx[cls_name]
        sims = sim_mat[cls_idx].copy()
        sims[cls_idx] = -1.0
        nearest_idx = int(sims.argmax())
        nearest_name = next(k for k, v in label_to_idx.items() if v == nearest_idx)

        details[cls_name] = {
            "label_id": cls_id,
            "train_support": int(train_counts.get(cls_name, 0)),
            "val_support": len(rows_out),
            "predicted_as_counts": dict(pred_counts.most_common()),
            "mean_true_class_prob": round(float(np.mean(true_probs)), 4) if true_probs else 0.0,
            "max_true_class_prob": round(float(np.max(true_probs)), 4) if true_probs else 0.0,
            "median_true_class_rank": float(np.median(ranks)) if ranks else None,
            "in_top3_count": sum(1 for r in ranks if r <= 3),
            "nearest_train_centroid": nearest_name,
            "nearest_train_centroid_sim": round(float(sims[nearest_idx]), 4),
            "examples": rows_out,
        }
    return details


def summarize_confidence_distributions(
    confidences: np.ndarray,
    margins: np.ndarray,
    correct: np.ndarray,
) -> dict[str, Any]:
    """Summarize top-1 confidence and top-1 minus top-2 margin for right vs wrong."""

    def _stats(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {}
        return {
            "count": int(len(arr)),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=0)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    corr_mask = np.asarray(correct, dtype=bool)
    err_mask = ~corr_mask
    return {
        "top1_confidence_correct": _stats(confidences[corr_mask]),
        "top1_confidence_incorrect": _stats(confidences[err_mask]),
        "margin_correct": _stats(margins[corr_mask]),
        "margin_incorrect": _stats(margins[err_mask]),
    }
