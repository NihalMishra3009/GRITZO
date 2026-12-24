"""Phase 5C.2: cross-fitted routing policy optimization and cost sensitivity.

Evaluates ``always_route``, ``confidence_only``, ``confidence_margin``, and
``energy_guarded`` policies against target automatic prediction accuracies of
97.5%, 98.0%, and 99.0% using strict 5-fold stratified cross-fitting on
``val.jsonl`` (``EXP-005`` + ``CAL-001``).

Important guardrails:
- Official ``test.jsonl`` is NEVER accessed.
- Synthetic Phase 5B.2 probes are NEVER used for threshold optimization; they
  are replayed strictly as a post-hoc diagnostic for OOS false acceptance.
- Suspected OOS queries are routed to ``suspected_oos_review`` (clarification
  or manual review), never outright customer rejection.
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
    OperationalCostConfig,
    cross_fit_optimize_policy,
    load_support_team_map,
    predict_policy_masks,
    run_cost_sensitivity,
)
from training.data import load_train_val_records  # noqa: E402
from uncertainty import calibrated_max_prob, energy_score, top1_top2_margin  # noqa: E402

CAL_PARAMS_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"
TEAM_MAP_PATH = SCRIPT_DIR.parent / "configs" / "support_team_map.json"
TARGETS = (0.975, 0.98, 0.99)
SEED = 42
N_SPLITS = 5


def _diagnostic_oos_replay(
    probe_preds_path: Path,
    policy_runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Replay cross-fit mean thresholds on Phase 5B.2 probes (diagnostic only)."""
    if not probe_preds_path.exists():
        return None
    rows = [
        json.loads(line)
        for line in probe_preds_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    cats = np.array([r["category"] for r in rows])
    msp = np.array([float(r["calibrated_conf"]) for r in rows])
    margin = np.array([1.0 - float(r["signals"]["margin_uncertainty"]) for r in rows])
    energy = np.array([float(r["signals"]["energy"]) for r in rows])
    oos_mask = np.isin(cats, ["unrelated_request", "unsupported_banking"])
    typo_mask = cats == "informal_typo_abbrev"
    ctrl_mask = cats == "in_scope_control"
    multi_mask = cats == "multi_intent"

    results: dict[str, Any] = {}
    for run in policy_runs:
        key = (
            "always_route"
            if run["policy_family"] == "always_route"
            else f"{run['policy_family']}@{run['target_accuracy'] * 100:.1f}"
        )
        auto, sus_oos = predict_policy_masks(
            run["policy_family"],
            msp=msp,
            margin=margin,
            energy=energy,
            thresholds=run["mean_fold_thresholds"],
        )
        results[key] = {
            "oos_false_accept_count": int((auto & oos_mask).sum()),
            "oos_total": int(oos_mask.sum()),
            "oos_false_accept_rate": round(float((auto & oos_mask).sum() / oos_mask.sum()), 4),
            "oos_routed_to_manual_review": int(((~auto) & oos_mask).sum()),
            "oos_flagged_as_suspected_oos": int((sus_oos & oos_mask).sum()),
            "typo_auto_rate": round(float((auto & typo_mask).sum() / typo_mask.sum()), 4),
            "typo_suspected_oos_rate": round(
                float((sus_oos & typo_mask).sum() / typo_mask.sum()), 4
            ),
            "control_auto_rate": round(float((auto & ctrl_mask).sum() / ctrl_mask.sum()), 4),
            "multi_intent_auto_rate": round(float((auto & multi_mask).sum() / multi_mask.sum()), 4),
        }
    return {
        "note": "Diagnostic replay only — thresholds were NEVER optimized on synthetic probes.",
        "probe_count": len(rows),
        "oos_probe_count": int(oos_mask.sum()),
        "by_policy": results,
    }


def _save_plots(
    *,
    out_dir: Path,
    policy_runs: list[dict[str, Any]],
    sensitivity: list[dict[str, Any]],
    probe_replay: dict[str, Any] | None,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "always_route": "#718096",
        "confidence_only": "#2b6cb0",
        "confidence_margin": "#2f855a",
        "energy_guarded": "#805ad5",
    }
    labels = {
        "always_route": "Always-Route",
        "confidence_only": "Confidence-Only",
        "confidence_margin": "Conf + Margin",
        "energy_guarded": "Energy-Guarded (q98)",
    }

    # 1. Coverage vs achieved OOF intent & team accuracy.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    for fam in ("confidence_only", "confidence_margin", "energy_guarded"):
        sub = [r for r in policy_runs if r["policy_family"] == fam]
        cov = [r["oof_metrics"]["auto_coverage"] * 100.0 for r in sub]
        iacc = [r["oof_metrics"]["auto_intent_accuracy"] * 100.0 for r in sub]
        tacc = [r["oof_metrics"]["auto_team_accuracy"] * 100.0 for r in sub]
        ax1.plot(cov, iacc, marker="o", label=labels[fam], color=colors[fam], linewidth=2)
        ax2.plot(cov, tacc, marker="s", label=labels[fam], color=colors[fam], linewidth=2)

    base = next(r for r in policy_runs if r["policy_family"] == "always_route")["oof_metrics"]
    ax1.scatter(
        [100.0],
        [base["auto_intent_accuracy"] * 100.0],
        color=colors["always_route"],
        marker="*",
        s=120,
        zorder=5,
        label="Always-Route (100%)",
    )
    ax2.scatter(
        [100.0],
        [base["auto_team_accuracy"] * 100.0],
        color=colors["always_route"],
        marker="*",
        s=120,
        zorder=5,
        label="Always-Route (100%)",
    )
    for tgt in TARGETS:
        ax1.axhline(tgt * 100.0, linestyle=":", color="#a0aec0", linewidth=0.9)
    ax1.set_title("OOF Intent Accuracy vs Automation Coverage")
    ax1.set_xlabel("OOF Automation Coverage (%)")
    ax1.set_ylabel("OOF Auto Intent Accuracy (%)")
    ax1.set_ylim(90.5, 100.2)
    ax1.grid(alpha=0.25)

    ax2.set_title("OOF Support-Team Accuracy vs Automation Coverage")
    ax2.set_xlabel("OOF Automation Coverage (%)")
    ax2.set_ylabel("OOF Auto Team Accuracy (%)")
    ax2.set_ylim(93.0, 100.2)
    ax2.grid(alpha=0.25)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        "Phase 5C.2 — Cross-Fitted Routing Optimization (val.jsonl, 5-fold OOF)", fontsize=12
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    p1 = out_dir / "policy_coverage_vs_accuracy.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Cost sensitivity (manual_review_cost = 10) + intent vs team residual errors @ 98%.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    scen10 = [s for s in sensitivity if s["manual_review_cost"] == 10.0]
    ratios = [s["ratio_wrong_to_review"] for s in scen10]
    compare_keys = [
        ("always_route", "Always-Route", colors["always_route"]),
        ("confidence_only@98", "Conf-Only @98%", colors["confidence_only"]),
        ("confidence_margin@98", "Conf+Margin @98%", colors["confidence_margin"]),
        ("energy_guarded@98", "Energy-Guarded @98%", colors["energy_guarded"]),
    ]
    for key, lbl, col in compare_keys:
        ys = [s["costs"][key] for s in scen10]
        ax1.plot(ratios, ys, marker="o", label=lbl, color=col, linewidth=2)
    ax1.set_title("Illustrative Cost / 1k ID Queries (Review Cost = 10)")
    ax1.set_xlabel("Wrong-Auto Base / Review Cost Ratio")
    ax1.set_ylabel("Illustrative Cost per 1,000 Queries")
    ax1.set_xticks(ratios)
    ax1.set_xticklabels([f"{r:g}x" for r in ratios])
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, frameon=False)

    err_runs = [
        next(
            r
            for r in policy_runs
            if r["policy_family"] == fam and (fam == "always_route" or r["target_accuracy"] == 0.98)
        )
        for fam in ("always_route", "confidence_only", "confidence_margin", "energy_guarded")
    ]
    x = np.arange(len(err_runs))
    width = 0.35
    i_err = [r["oof_metrics"]["residual_intent_errors"] for r in err_runs]
    t_err = [r["oof_metrics"]["residual_team_errors"] for r in err_runs]
    b1 = ax2.bar(x - width / 2, i_err, width=width, label="Residual Intent Errors", color="#dd6b20")
    b2 = ax2.bar(x + width / 2, t_err, width=width, label="Residual Team Errors", color="#319795")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{int(h)}", ha="center", size=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        ["Always\nRoute", "Conf-Only\n@98%", "Conf+Margin\n@98%", "Energy\n@98%"], fontsize=8
    )
    ax2.set_ylabel("Count (out of 2,001 val queries)")
    ax2.set_ylim(0, max(i_err) * 1.18)
    ax2.set_title("Residual Errors: Intent-Level vs Support-Team-Level")
    ax2.legend(fontsize=8, frameon=False)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 5C.2 — Illustrative Cost Sensitivity & Residual Errors", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "cost_sensitivity_analysis.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    plots = [p1.name, p2.name]

    # 3. Diagnostic OOS false-accept replay on synthetic probes (target = 98.0%).
    if probe_replay is not None:
        keys = [
            "always_route",
            "confidence_only@98.0",
            "confidence_margin@98.0",
            "energy_guarded@98.0",
        ]
        short = ["Always\nRoute", "Conf-Only\n@98%", "Conf+Margin\n@98%", "Energy\n@98%"]
        oos_fa = [probe_replay["by_policy"][k]["oos_false_accept_rate"] * 100.0 for k in keys]
        typo_auto = [probe_replay["by_policy"][k]["typo_auto_rate"] * 100.0 for k in keys]
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        px = np.arange(len(keys))
        b1 = ax.bar(
            px - 0.18, oos_fa, width=0.34, label="OOS False-Accept Rate (n=30)", color="#c53030"
        )
        b2 = ax.bar(
            px + 0.18,
            typo_auto,
            width=0.34,
            label="Informal/Typo Auto Rate (n=15)",
            color="#2b6cb0",
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", size=8
                )
        ax.set_xticks(px)
        ax.set_xticklabels(short, fontsize=9)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Phase 5C.2 — Diagnostic Replay on Synthetic Probes (NOT used for tuning)")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p3 = out_dir / "oos_false_accept_diagnostic.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        plots.append(p3.name)

    return plots


def main() -> int:
    load_workspace_env()
    paths = get_storage_paths()
    cal_params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
    temperature = float(cal_params["temperature_final"])

    val_logits = np.load(
        paths["INTENTFIT_OUTPUTS_DIR"] / "phase5a" / "calibration" / "val_logits.npy"
    )
    _, val_rows, id2label, _ = load_train_val_records(paths["INTENTFIT_DATA_DIR"] / "splits")
    team_map = load_support_team_map(TEAM_MAP_PATH, expected_intents=set(id2label.values()))

    probs = softmax_with_temperature(val_logits, temperature)
    msp = calibrated_max_prob(probs)
    margin = top1_top2_margin(probs)
    energy = energy_score(val_logits, temperature=temperature)
    pred_ids = np.argmax(probs, axis=1)
    y_true_ids = np.array([int(r["label"]) for r in val_rows])
    pred_intents = [id2label[int(c)] for c in pred_ids]
    true_intents = [id2label[int(c)] for c in y_true_ids]
    intent_correct = pred_ids == y_true_ids
    risk_tiers = [team_map.risk_for(t) for t in true_intents]
    base_cost_cfg = OperationalCostConfig()

    policy_runs: list[dict[str, Any]] = [
        cross_fit_optimize_policy(
            "always_route",
            msp=msp,
            margin=margin,
            energy=energy,
            y_true_ids=y_true_ids,
            pred_intents=pred_intents,
            true_intents=true_intents,
            team_map=team_map,
            target_accuracy=0.98,
            cost_cfg=base_cost_cfg,
            n_splits=N_SPLITS,
            seed=SEED,
        )
    ]
    for fam in ("confidence_only", "confidence_margin", "energy_guarded"):
        for tgt in TARGETS:
            policy_runs.append(
                cross_fit_optimize_policy(
                    fam,
                    msp=msp,
                    margin=margin,
                    energy=energy,
                    y_true_ids=y_true_ids,
                    pred_intents=pred_intents,
                    true_intents=true_intents,
                    team_map=team_map,
                    target_accuracy=tgt,
                    cost_cfg=base_cost_cfg,
                    n_splits=N_SPLITS,
                    seed=SEED,
                    energy_quantile=0.98,
                )
            )

    sensitivity = run_cost_sensitivity(
        policy_runs,
        intent_correct=intent_correct,
        risk_tiers=risk_tiers,
    )
    probe_preds_path = (
        paths["INTENTFIT_OUTPUTS_DIR"] / "phase5b" / "m2_probes" / "eval_probe_predictions.jsonl"
    )
    probe_replay = _diagnostic_oos_replay(probe_preds_path, policy_runs)

    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5c" / "m2_optimization"
    plots = _save_plots(
        out_dir=out_dir,
        policy_runs=policy_runs,
        sensitivity=sensitivity,
        probe_replay=probe_replay,
    )

    # Strip large boolean masks before writing JSON summary.
    serializable_runs = [
        {k: v for k, v in r.items() if k not in ("oof_auto_mask", "oof_oos_mask")}
        for r in policy_runs
    ]
    team_counts = dict(Counter(team_map.intent_to_team.values()))
    risk_counts = dict(Counter(team_map.intent_to_risk.values()))
    summary = {
        "model": cal_params["selected_experiment_id"],
        "temperature_used": temperature,
        "protocol": f"Stratified {N_SPLITS}-fold cross-fitting on val.jsonl (seed={SEED}).",
        "validation_reuse_disclosure": (
            "val.jsonl was previously used for Phase 4 model selection (EXP-005), "
            "Phase 5A temperature scaling (CAL-001), Phase 5B.1 uncertainty comparison, "
            "and Phase 5C threshold cross-fitting. Treat OOF numbers as optimistic "
            "estimates pending final blind test.jsonl evaluation."
        ),
        "oos_handling_policy": (
            "Suspected OOS inputs route to suspected_oos_review (clarification or "
            "manual review), never outright customer rejection."
        ),
        "test_set_accessed": False,
        "team_mapping_summary": {
            "num_intents": len(team_map.intent_to_team),
            "team_counts": team_counts,
            "risk_tier_counts": risk_counts,
        },
        "base_cost_assumptions_illustrative": {
            "note": "Illustrative engineering assumptions only, NOT real bank billing data.",
            "auto_handle_cost": base_cost_cfg.auto_handle_cost,
            "manual_review_cost": base_cost_cfg.manual_review_cost,
            "wrong_auto_base_cost": base_cost_cfg.wrong_auto_base_cost,
            "oos_false_accept_cost": base_cost_cfg.oos_false_accept_cost,
            "risk_multipliers": base_cost_cfg.risk_multipliers,
        },
        "runs": serializable_runs,
        "cost_sensitivity": sensitivity,
        "diagnostic_probe_replay": probe_replay,
        "plots": plots,
    }
    (out_dir / "routing_optimization_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Phase 5C.2 complete | teams={len(team_counts)} | intents={len(risk_tiers)}")
    for r in serializable_runs:
        m = r["oof_metrics"]
        tgt_s = (
            "base" if r["policy_family"] == "always_route" else f"{r['target_accuracy'] * 100:.1f}%"
        )
        print(
            f"  {r['policy_family']:<18} {tgt_s:<5} | cov={m['auto_coverage']:.3f} | "
            f"int_acc={m['auto_intent_accuracy']:.4f} | team_acc={m['auto_team_accuracy']:.4f} | "
            f"res_err={m['residual_intent_errors']:3d}/{m['residual_team_errors']:3d} | "
            f"cost/1k={m['illustrative_cost_per_1000']:.1f}"
        )
    if probe_replay is not None:
        print("  Diagnostic OOS false-accept @98% (n=30 OOS synthetic probes):")
        for k in (
            "always_route",
            "confidence_only@98.0",
            "confidence_margin@98.0",
            "energy_guarded@98.0",
        ):
            p = probe_replay["by_policy"][k]
            print(
                f"    {k:<24} oos_fa={p['oos_false_accept_count']:2d}/30 "
                f"({p['oos_false_accept_rate']:.3f}) | typo_auto={p['typo_auto_rate']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
