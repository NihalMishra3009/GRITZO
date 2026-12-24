"""Phase 5C.1: calibrate and evaluate the intelligent routing policy on val.jsonl.

Policy thresholds are derived strictly from in-distribution ``val.jsonl``
cached logits (``EXP-005`` + ``CAL-001``). Official ``test.jsonl`` is never
accessed. Synthetic Phase 5B.2 eval probes are replayed strictly as a
*diagnostic* check (never used to choose or optimize thresholds).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration import softmax_with_temperature  # noqa: E402
from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from routing import (  # noqa: E402
    RoutingAction,
    RoutingPolicyConfig,
    evaluate_routing_decisions,
    route_batch,
    route_from_signals,
)
from training.data import load_train_val_records  # noqa: E402
from uncertainty import energy_score  # noqa: E402

CAL_PARAMS_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"
OUT_POLICY_PATH = SCRIPT_DIR.parent / "configs" / "routing_policy_exp005.json"


def _candidate_profiles(energy_vec: np.ndarray, temperature: float) -> list[RoutingPolicyConfig]:
    """Build interpretable validation-quantile candidate routing profiles."""
    q98_e = float(round(np.quantile(energy_vec, 0.98), 4))
    q99_e = float(round(np.quantile(energy_vec, 0.99), 4))
    q95_e = float(round(np.quantile(energy_vec, 0.95), 4))
    return [
        RoutingPolicyConfig(
            policy_id="ROUTE-CONSERVATIVE",
            temperature=temperature,
            oos_energy_threshold=q98_e,
            auto_min_msp=0.90,
            auto_min_margin=0.80,
            clarify_min_msp=0.55,
            clarify_min_margin=0.25,
            notes="High-precision auto-handling; energy OOS guardrail at val q98.",
        ),
        RoutingPolicyConfig(
            policy_id="ROUTE-BALANCED",
            temperature=temperature,
            oos_energy_threshold=q98_e,
            auto_min_msp=0.85,
            auto_min_margin=0.70,
            clarify_min_msp=0.50,
            clarify_min_margin=0.20,
            notes="Balanced coverage (~85%+) and safety; energy OOS guardrail at val q98.",
        ),
        RoutingPolicyConfig(
            policy_id="ROUTE-HIGH-COV",
            temperature=temperature,
            oos_energy_threshold=q99_e,
            auto_min_msp=0.75,
            auto_min_margin=0.55,
            clarify_min_msp=0.45,
            clarify_min_margin=0.15,
            notes="Higher auto-coverage; stricter OOS energy guardrail at val q99.",
        ),
        RoutingPolicyConfig(
            policy_id="ROUTE-STRICT-OOS",
            temperature=temperature,
            oos_energy_threshold=q95_e,
            auto_min_msp=0.85,
            auto_min_margin=0.70,
            clarify_min_msp=0.50,
            clarify_min_margin=0.20,
            notes="Aggressive OOS guardrail at val q95 (higher ID false-reject trade-off).",
        ),
    ]


def _diagnostic_probe_replay(
    probe_preds_path: Path,
    config: RoutingPolicyConfig,
) -> dict[str, Any] | None:
    """Replay the frozen policy on Phase 5B.2 eval probes (diagnostic only)."""
    if not probe_preds_path.exists():
        return None
    rows = [
        json.loads(line)
        for line in probe_preds_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_cat: dict[str, Counter[str]] = {}
    for row in rows:
        cat = str(row["category"])
        sig = row["signals"]
        top_k = tuple({"intent": name, "probability": None} for name in row["top3_intents"])
        dec = route_from_signals(
            predicted_intent=row["predicted_intent"],
            calibrated_confidence=float(row["calibrated_conf"]),
            margin=1.0 - float(sig["margin_uncertainty"]),
            norm_entropy=float(sig["normalized_entropy"]),
            energy=float(sig["energy"]),
            top_k_candidates=top_k,
            config=config,
        )
        by_cat.setdefault(cat, Counter())[dec.action.value] += 1

    return {
        "note": "Diagnostic replay only — thresholds were NOT tuned on synthetic probes.",
        "eval_probe_count": len(rows),
        "by_category": {
            cat: {act.value: int(counts.get(act.value, 0)) for act in RoutingAction}
            for cat, counts in sorted(by_cat.items())
        },
    }


def _save_tradeoff_plot(
    out_dir: Path,
    profile_results: list[dict[str, Any]],
    selected_id: str,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        f"{r['config']['policy_id'].replace('ROUTE-', '')}\n"
        f"(auto≥{r['config']['auto_min_msp']:.2f})"
        + (" *" if r["config"]["policy_id"] == selected_id else "")
        for r in profile_results
    ]
    actions = [
        (RoutingAction.AUTO_HANDLE.value, "Auto-Handle", "#2f855a"),
        (RoutingAction.CLARIFY_WITH_TOP_K.value, "Clarify (Top-3)", "#dd6b20"),
        (RoutingAction.HUMAN_ESCALATE.value, "Human Escalate", "#2b6cb0"),
        (RoutingAction.SUSPECTED_OOS_REVIEW.value, "Suspected OOS Review", "#c53030"),
    ]
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels), dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for key, title, color in actions:
        vals = np.array([r["val_metrics"]["tiers"][key]["share"] * 100.0 for r in profile_results])
        ax1.bar(x, vals, bottom=bottom, label=title, color=color, alpha=0.88)
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Validation Share (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Routing Tier Distribution (val.jsonl, n = 2,001)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2, fontsize=8, frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    auto_acc = [r["val_metrics"]["auto_accuracy"] * 100.0 for r in profile_results]
    err_catch = [r["val_metrics"]["error_interception_rate"] * 100.0 for r in profile_results]
    width = 0.34
    b1 = ax2.bar(x - width / 2, auto_acc, width=width, label="Auto-Handle Acc (%)", color="#2f855a")
    b2 = ax2.bar(
        x + width / 2, err_catch, width=width, label="Error Catch Rate (%)", color="#4a5568"
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", size=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Auto-Handle Accuracy vs Error Interception")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2, fontsize=8, frameon=False)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 5C.1 — Candidate Routing Policy Trade-offs (* = selected)", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "routing_tier_tradeoff.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path.name


def main() -> int:
    load_workspace_env()
    paths = get_storage_paths()
    cal_params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
    temperature = float(cal_params["temperature_final"])

    val_logits = np.load(
        paths["INTENTFIT_OUTPUTS_DIR"] / "phase5a" / "calibration" / "val_logits.npy"
    )
    _, val_rows, id2label, _ = load_train_val_records(paths["INTENTFIT_DATA_DIR"] / "splits")
    y_true_intents = [id2label[int(r["label"])] for r in val_rows]

    # Verify softmax calibration still aligns cleanly with saved logits.
    probs = softmax_with_temperature(val_logits, temperature)
    if probs.shape != (len(val_rows), len(id2label)):
        raise ValueError("Cached validation logits shape does not match val.jsonl.")

    val_energy = energy_score(val_logits, temperature=temperature)
    profiles = _candidate_profiles(val_energy, temperature)

    profile_results: list[dict[str, Any]] = []
    for cfg in profiles:
        decisions = route_batch(val_logits, id2label, cfg)
        metrics = evaluate_routing_decisions(decisions, y_true_intents)
        profile_results.append({"config": cfg.to_dict(), "val_metrics": metrics})

    # Select ROUTE-BALANCED if auto_accuracy >= 0.975, else fall back to ROUTE-CONSERVATIVE.
    balanced = next(r for r in profile_results if r["config"]["policy_id"] == "ROUTE-BALANCED")
    selected_entry = (
        balanced
        if balanced["val_metrics"]["auto_accuracy"] >= 0.975
        else next(r for r in profile_results if r["config"]["policy_id"] == "ROUTE-CONSERVATIVE")
    )
    selected_cfg = RoutingPolicyConfig(**selected_entry["config"])
    selected_cfg.save(OUT_POLICY_PATH)

    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5c" / "m1_routing"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_preds_path = (
        paths["INTENTFIT_OUTPUTS_DIR"] / "phase5b" / "m2_probes" / "eval_probe_predictions.jsonl"
    )
    probe_replay = _diagnostic_probe_replay(probe_preds_path, selected_cfg)
    plot_name = _save_tradeoff_plot(out_dir, profile_results, selected_cfg.policy_id)

    summary = {
        "model": cal_params["selected_experiment_id"],
        "temperature_used": temperature,
        "selected_policy_id": selected_cfg.policy_id,
        "selected_policy_path": str(OUT_POLICY_PATH.relative_to(SCRIPT_DIR.parent)),
        "selection_rule": (
            "Quantile-based val-only profiles; choose ROUTE-BALANCED when "
            "auto_accuracy >= 0.975, else ROUTE-CONSERVATIVE. "
            "Official test.jsonl untouched."
        ),
        "test_set_accessed": False,
        "profiles": profile_results,
        "selected_val_metrics": selected_entry["val_metrics"],
        "diagnostic_probe_replay": probe_replay,
        "plot": plot_name,
    }
    (out_dir / "routing_eval_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Phase 5C.1 complete | selected={selected_cfg.policy_id}")
    for entry in profile_results:
        cid = entry["config"]["policy_id"]
        m = entry["val_metrics"]
        print(
            f"  {cid:<18} | auto_cov={m['auto_coverage']:.3f} | "
            f"auto_acc={m['auto_accuracy']:.4f} | err_catch={m['error_interception_rate']:.3f} | "
            f"id_oos_rev={m['id_suspected_oos_review_rate']:.3f}"
        )
    if probe_replay is not None:
        print("  Diagnostic synthetic probe replay (NOT used for tuning):")
        for cat, counts in probe_replay["by_category"].items():
            print(f"    {cat:<22} {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
