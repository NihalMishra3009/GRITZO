"""Modular exploratory data analysis utilities for IntentFit (BANKING77)."""

from .linguistic import analyze_informal_and_typos, is_edit_distance_1
from .plotting import save_eda_plots
from .quality import (
    analyze_quality_and_duplicates,
    load_jsonl,
    normalize_nopunct,
    normalize_ws_lower,
    percentile_summary,
    select_representative_examples,
)
from .similarity import analyze_intent_similarity

__all__ = [
    "analyze_informal_and_typos",
    "analyze_intent_similarity",
    "analyze_quality_and_duplicates",
    "is_edit_distance_1",
    "load_jsonl",
    "normalize_nopunct",
    "normalize_ws_lower",
    "percentile_summary",
    "save_eda_plots",
    "select_representative_examples",
]
