"""Matplotlib visualization helpers for Phase 1 BANKING77 EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_eda_plots(
    *,
    out_dir: Path,
    class_counts: dict[str, int],
    char_lens: list[int],
    word_lens: list[int],
    token_lens: list[int],
    sim_sub_mat: Any,
    sim_sub_labels: list[str],
    informal_stats: dict[str, Any],
    dup_stats: dict[str, Any],
) -> list[str]:
    """Generate and save the four Phase 1 diagnostic figures to ``out_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    saved: list[str] = []

    # 1. Class distribution across all intents.
    sorted_items = sorted(class_counts.items(), key=lambda kv: kv[1])
    names = [k for k, _ in sorted_items]
    counts = [v for _, v in sorted_items]
    mean_cnt = float(np.mean(counts))

    fig, ax = plt.subplots(figsize=(11, 16))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, color="#2b6cb0", height=0.78)
    ax.axvline(
        mean_cnt, color="#c53030", linestyle="--", linewidth=1.2, label=f"Mean ({mean_cnt:.1f})"
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(f"Examples in official train split (n = {sum(counts):,})")
    ax.set_title("BANKING77 Class Distribution (Official Train Split, All 77 Intents)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Message and DistilBERT token length distributions.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        (char_lens, "Character Length", "Characters", "#2b6cb0"),
        (word_lens, "Word Count", "Words", "#2f855a"),
        (token_lens, "DistilBERT Token Length (incl. [CLS]/[SEP])", "Tokens", "#b7791f"),
    ]
    for ax, (vals, title, xlabel, color) in zip(axes, specs, strict=True):
        ax.hist(vals, bins=40, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
        p95 = float(np.percentile(vals, 95))
        p99 = float(np.percentile(vals, 99))
        ax.axvline(p95, color="#c53030", linestyle="--", linewidth=1.2, label=f"p95 = {p95:.0f}")
        ax.axvline(p99, color="#1a202c", linestyle=":", linewidth=1.2, label=f"p99 = {p99:.0f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"BANKING77 Length Distributions (Official Train Split, n = {len(char_lens):,})",
        fontsize=12,
    )
    fig.tight_layout()
    p2 = out_dir / "length_distributions.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Intent similarity heatmap for the top closely related intents.
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(sim_sub_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(sim_sub_labels)))
    ax.set_yticks(np.arange(len(sim_sub_labels)))
    ax.set_xticklabels(sim_sub_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sim_sub_labels, fontsize=8)
    ax.set_title(
        f"Top-{len(sim_sub_labels)} Closely Related Intents (TF-IDF Centroid Cosine Similarity)"
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")
    fig.tight_layout()
    p3 = out_dir / "intent_similarity_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Informal language, formatting, and duplicate overlap signals.
    metric_pairs = [
        ("No ending punctuation", informal_stats["no_ending_punctuation"]["pct"]),
        ("Question w/o '?'", informal_stats["question_word_without_qmark"]["pct"]),
        ("Apostrophe contractions", informal_stats["has_apostrophe_contraction"]["pct"]),
        ("Missing apostrophes", informal_stats["missing_apostrophe_contractions"]["pct"]),
        ("Domain acronyms", informal_stats["has_domain_acronyms"]["pct"]),
        ("Digits / currency", informal_stats["has_digits_or_currency"]["pct"]),
        ("Chat abbreviations", informal_stats["has_chat_abbreviations"]["pct"]),
        ("All lowercase", informal_stats["all_lowercase"]["pct"]),
        ("Non-ASCII chars", informal_stats["has_non_ascii"]["pct"]),
        ("Repeated punctuation", informal_stats["has_repeated_punctuation"]["pct"]),
        ("Elongated words", informal_stats["has_character_elongation"]["pct"]),
        ("Norm. dup. train->val overlap", dup_stats["normalized_lower_ws"]["val_overlap_pct"]),
    ]
    metric_pairs.sort(key=lambda item: item[1])
    labels_p = [m[0] for m in metric_pairs]
    pcts_p = [m[1] for m in metric_pairs]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(labels_p))
    ax.barh(y_pos, pcts_p, color="#4a5568", height=0.68)
    for y, pct in zip(y_pos, pcts_p, strict=True):
        ax.text(pct + 0.5, y, f"{pct:.2f}%", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_p, fontsize=9)
    ax.set_xlim(0, max(pcts_p) * 1.18 if pcts_p else 10)
    ax.set_xlabel("Percentage of rows")
    ax.set_title("Informal Language, Formatting & Duplicate Overlap Signals (Official Train Split)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "noise_and_patterns.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved
