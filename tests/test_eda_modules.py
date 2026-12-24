"""Unit tests for modular EDA utilities under scripts/eda/."""

from __future__ import annotations

from eda import (
    analyze_informal_and_typos,
    analyze_intent_similarity,
    analyze_quality_and_duplicates,
    is_edit_distance_1,
    normalize_nopunct,
    normalize_ws_lower,
    percentile_summary,
    select_representative_examples,
)


def test_normalization_helpers() -> None:
    assert normalize_ws_lower("  Hello\n\tWORLD  ") == "hello world"
    assert normalize_nopunct("Has my top-up gone through?") == "has my top up gone through"


def test_is_edit_distance_1() -> None:
    assert is_edit_distance_1("account", "acount") is True  # deletion
    assert is_edit_distance_1("money", "moeney") is True  # insertion
    assert is_edit_distance_1("using", "usign") is True  # transposition
    assert is_edit_distance_1("charge", "chargs") is True  # substitution
    assert is_edit_distance_1("account", "account") is False  # identical
    assert is_edit_distance_1("account", "transfer") is False  # far apart


def test_percentile_summary_basic() -> None:
    summary = percentile_summary([10, 20, 30, 40, 50])
    assert summary["p0"] == 10.0
    assert summary["p50"] == 30.0
    assert summary["p100"] == 50.0
    assert summary["mean"] == 30.0


def test_quality_and_duplicates_detects_overlap_and_conflict() -> None:
    train_rows = [
        {"source_index": 0, "text": "Has my top up gone through?", "label": 0, "label_name": "a"},
        {"source_index": 1, "text": "Where is my card?", "label": 1, "label_name": "b"},
        {"source_index": 2, "text": "   ", "label": 1, "label_name": "b"},
    ]
    val_rows = [
        {"source_index": 3, "text": "Has my top-up gone through?", "label": 1, "label_name": "b"},
        {"source_index": 4, "text": "\nWhere is my card?", "label": 1, "label_name": "b"},
    ]
    all_rows = train_rows + val_rows

    res = analyze_quality_and_duplicates(all_rows, train_rows, val_rows)

    assert res["missing_text"] == 0
    assert res["empty_text"] == 0
    assert res["whitespace_only_text"] == 1
    assert res["exact"]["duplicate_groups"] == 0
    assert res["normalized_lower_ws"]["val_rows_overlapping_train"] == 1
    assert res["normalized_nopunct"]["val_rows_overlapping_train"] == 2
    assert res["normalized_nopunct"]["conflicting_label_groups"] == 1


def test_id_is_not_double_counted_as_missing_apostrophe() -> None:
    stats = analyze_informal_and_typos(["Please verify my ID right now"])

    assert stats["has_domain_acronyms"]["count"] == 1
    assert stats["missing_apostrophe_contractions"]["count"] == 0
    assert dict(stats["top_domain_acronyms"]) == {"id": 1}


def test_informal_stats_detects_typo_and_currency() -> None:
    texts = ["please check my account balance"] * 25 + [
        "please check my acount balance for £10 pls!!"
    ]
    stats = analyze_informal_and_typos(texts)

    assert stats["has_digits_or_currency"]["count"] == 1
    assert stats["has_non_ascii"]["count"] == 1
    assert stats["has_chat_abbreviations"]["count"] == 1
    assert stats["has_repeated_punctuation"]["count"] == 1
    assert any(item["token"] == "acount" for item in stats["typo_candidates_sample"])


def test_select_representative_examples_picks_short_median_long() -> None:
    rows = [
        {"source_index": 1, "text": "short", "label_name": "x"},
        {"source_index": 2, "text": "medium len text", "label_name": "x"},
        {"source_index": 3, "text": "this is a much longer sample message", "label_name": "x"},
    ]
    reps = select_representative_examples(rows, ["x", "empty_cls"])

    assert [item["role"] for item in reps["x"]] == ["short", "median", "long"]
    assert reps["empty_cls"] == []


def test_analyze_intent_similarity_returns_expected_shapes() -> None:
    texts = [
        "refund payment missing",
        "refund request money back",
        "card pin blocked atm",
        "wrong pin blocked card",
        "exchange rate currency fee",
        "foreign exchange rate wrong",
    ]
    labels = ["refund", "refund", "pin", "pin", "fx", "fx"]
    summary, sub_mat, sub_labels = analyze_intent_similarity(
        texts, labels, ["refund", "pin", "fx"], top_k_heatmap=2
    )

    assert len(summary["top_25_similar_intent_pairs"]) == 3
    assert sub_mat.shape == (2, 2)
    assert len(sub_labels) == 2
