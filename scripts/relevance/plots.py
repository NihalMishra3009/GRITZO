"""Standalone plotting utility for Phase 5E semantic relevance evaluation.

Generates the three comparison charts directly from a saved
``phase5e_results.json`` summary without requiring PyTorch, model checkpoints,
or re-running evaluation experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_RESULTS_PATH = Path("outputs/phase5e/phase5e_results.json")
DEFAULT_OUT_DIR = Path("outputs/phase5e")

CATEGORY_ORDER = (
    "unrelated_everyday",
    "banking_word_unrelated",
    "unsupported_financial",
    "short_insufficient",
    "ambiguous_or_multi",
    "legit_short_banking",
    "informal_typo_abbrev",
    "clear_supported_banking",
)
CATEGORY_LABELS = (
    "Unrelated\n(OOS)",
    "Lexical\nTraps (OOS)",
    "Unsupported\nFin. (OOS)",
    "Short /\nInsuff. (Rev)",
    "Ambig. /\nMulti (Rev)",
    "Legit Short\n(ID)",
    "Informal /\nTypos (ID)",
    "Clear\nBanking (ID)",
)


def _plot_signal_auroc(results: dict[str, Any], out_dir: Path, plt: Any) -> Path:
    sig_rows = results["signal_auroc"]
    keys = list(sig_rows.keys())
    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.bar(
        x - w,
        [sig_rows[k]["eval_oos_vs_id"]["auroc"] for k in keys],
        w,
        label="OOS (36) vs ID Probes (36)",
        color="#2563eb",
    )
    ax.bar(
        x,
        [sig_rows[k]["eval_trap_vs_id"]["auroc"] for k in keys],
        w,
        label="Lexical Traps (12) vs ID Probes (36)",
        color="#d97706",
    )
    ax.bar(
        x + w,
        [sig_rows[k]["eval_oos_vs_val"]["auroc"] for k in keys],
        w,
        label="OOS (36) vs Real Val (2,001)",
        color="#059669",
    )
    ax.axhline(0.5, color="#6b7280", linestyle="--", linewidth=0.9, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("AUROC (higher = better OOS separation)")
    ax.set_title(
        "Phase 5E: OOS Detection AUROC — Uncertainty vs Semantic Relevance Signals",
        pad=26,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        fontsize=8.3,
        ncol=4,
        frameon=False,
    )
    fig.tight_layout()
    out_path = out_dir / "phase5e_signal_auroc.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_policy_tradeoff(results: dict[str, Any], out_dir: Path, plt: Any) -> Path:
    rows = results["policy_table_q02"]
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for r in rows:
        key = (
            round(r["eval_id_false_review_rate"] * 100, 2),
            round(r["eval_oos_far"] * 100, 2),
        )
        grouped.setdefault(key, []).append(r)

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    anchor_offsets = [
        (0, -18),
        (6, -54),
        (12, -14),
        (-24, -22),
        (0, -18),
        (12, -56),
        (-22, -24),
        (-6, -72),
    ]
    for idx, ((x_val, y_val), items) in enumerate(sorted(grouped.items())):
        has_base = any(it["policy"].startswith("BASE (") for it in items)
        has_combo = any("_OR_" in it["policy"] for it in items)
        color = "#dc2626" if has_base else ("#059669" if y_val == 0.0 else "#2563eb")
        marker = "D" if has_base else ("s" if has_combo else "o")
        ax.scatter(
            x_val,
            y_val,
            s=115 if has_base else 90,
            color=color,
            marker=marker,
            zorder=5,
            edgecolor="white",
            linewidth=0.9,
        )
        labels = [
            it["policy"].replace("BASE + ", "+").replace(" (val q02)", "").replace(" (q02)", "")
            for it in items
        ]
        dx, dy = anchor_offsets[idx % len(anchor_offsets)]
        ha = "left" if x_val < 46 else ("right" if x_val > 66 else "center")
        if x_val < 46:
            dx = 6
        elif x_val > 66:
            dx = -6
        ax.annotate(
            "\n".join(labels),
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            ha=ha,
            va="top" if dy < 0 else "bottom",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#f8fafc",
                "edgecolor": color,
                "alpha": 0.92,
                "linewidth": 0.8,
            },
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )
    ax.set_xlim(39, 75)
    ax.set_ylim(-0.45, 3.3)
    ax.set_xlabel("Unseen In-Scope Probe False Review Rate (%)  [lower = better]")
    ax.set_ylabel("Unseen OOS Probe False Acceptance Rate (%)  [lower = better]")
    ax.set_title("Phase 5E: OOS False Acceptance vs In-Scope False Review (val q02 Thresholds)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = out_dir / "phase5e_policy_tradeoff.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_category_rates(results: dict[str, Any], out_dir: Path, plt: Any) -> Path:
    sel_names = results["category_plot_policies"]
    mat = results["category_auto_rates"]
    x = np.arange(len(CATEGORY_ORDER))
    bw = 0.82 / max(len(sel_names), 1)
    palette = ("#dc2626", "#2563eb", "#059669", "#7c3aed", "#d97706")
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    for idx, pname in enumerate(sel_names):
        vals = [mat[pname][c] * 100 for c in CATEGORY_ORDER]
        offset = (idx - (len(sel_names) - 1) / 2.0) * bw
        ax.bar(x + offset, vals, bw, label=pname, color=palette[idx % len(palette)])
    ax.axvline(2.5, color="#374151", linestyle="--", linewidth=0.9)
    ax.axvline(4.5, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORY_LABELS, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Auto-Handle Rate (%)")
    ax.set_title(
        "Phase 5E: Auto-Handle Rate by Unseen Probe Category "
        "(Left = Lower Better, Right = Higher Better)"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", ncol=2)
    fig.tight_layout()
    out_path = out_dir / "phase5e_category_rates.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_phase5e_plots(results: dict[str, Any], out_dir: Path) -> list[str]:
    """Generate the three Phase 5E evaluation charts and return saved paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [
        _plot_signal_auroc(results, out_dir, plt),
        _plot_policy_tradeoff(results, out_dir, plt),
        _plot_category_rates(results, out_dir, plt),
    ]
    return [str(p) for p in saved]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase 5E plots from saved JSON results.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    for path in generate_phase5e_plots(payload, args.out_dir):
        print(f"[5E plot] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
