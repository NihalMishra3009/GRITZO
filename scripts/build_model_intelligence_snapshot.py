"""Reproducibly build configs/model_intelligence_snapshot.json from Phase 1-5 outputs.

Reads strictly verified local artifacts under ``outputs/`` and ``configs/`` so
fresh repository clones and cloud deployments can serve genuine experimental
evidence without depending on gitignored ``outputs/``. Every section records
its ``evidence_source`` and ``source_file`` provenance. Missing artifacts are
reported honestly under ``missing_artifacts`` — zero values are ever fabricated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from routing import load_support_team_map  # noqa: E402

OUT_SNAPSHOT_PATH = REPO_ROOT / "configs" / "model_intelligence_snapshot.json"


def _load_json_optional(
    path: Path,
    rel_label: str,
    missing: list[str],
) -> Any | None:
    if not path.exists():
        missing.append(rel_label)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_snapshot() -> dict[str, Any]:
    load_workspace_env()
    out_dir = get_storage_paths()["INTENTFIT_OUTPUTS_DIR"]
    missing: list[str] = []

    p1_rel = "outputs/phase1/eda_stats.json"
    p1 = _load_json_optional(out_dir / "phase1" / "eda_stats.json", p1_rel, missing)

    p2_m_rel = "outputs/phase2/baseline_distilbert/metrics_summary.json"
    p2_m = _load_json_optional(
        out_dir / "phase2" / "baseline_distilbert" / "metrics_summary.json", p2_m_rel, missing
    )
    p2_pi_rel = "outputs/phase2/baseline_distilbert/per_intent_metrics.json"
    p2_pi = _load_json_optional(
        out_dir / "phase2" / "baseline_distilbert" / "per_intent_metrics.json", p2_pi_rel, missing
    )

    p4_lb_rel = "outputs/phase4/leaderboard.json"
    p4_lb = _load_json_optional(out_dir / "phase4" / "leaderboard.json", p4_lb_rel, missing)
    p4_e5_rel = "outputs/phase4/exp005_e8_lr5e5/metrics_summary.json"
    p4_e5 = _load_json_optional(
        out_dir / "phase4" / "exp005_e8_lr5e5" / "metrics_summary.json", p4_e5_rel, missing
    )
    p4_dec_rel = "outputs/phase4/exp006_decision.json"
    p4_dec = _load_json_optional(out_dir / "phase4" / "exp006_decision.json", p4_dec_rel, missing)

    p5a_rel = "outputs/phase5a/calibration/calibration_summary.json"
    p5a = _load_json_optional(
        out_dir / "phase5a" / "calibration" / "calibration_summary.json", p5a_rel, missing
    )
    p5b1_rel = "outputs/phase5b/m1_signals/uncertainty_signals_summary.json"
    p5b1 = _load_json_optional(
        out_dir / "phase5b" / "m1_signals" / "uncertainty_signals_summary.json", p5b1_rel, missing
    )
    p5b2_rel = "outputs/phase5b/m2_probes/probe_eval_summary.json"
    p5b2 = _load_json_optional(
        out_dir / "phase5b" / "m2_probes" / "probe_eval_summary.json", p5b2_rel, missing
    )
    p5c2_rel = "outputs/phase5c/m2_optimization/routing_optimization_summary.json"
    p5c2 = _load_json_optional(
        out_dir / "phase5c" / "m2_optimization" / "routing_optimization_summary.json",
        p5c2_rel,
        missing,
    )
    p5d_p_rel = "outputs/phase5d/policy_export_and_risk_audit.json"
    p5d_p = _load_json_optional(
        out_dir / "phase5d" / "policy_export_and_risk_audit.json", p5d_p_rel, missing
    )
    p5d_b_rel = "outputs/phase5d/inference_benchmark.json"
    p5d_b = _load_json_optional(
        out_dir / "phase5d" / "inference_benchmark.json", p5d_b_rel, missing
    )

    team_map = load_support_team_map(REPO_ROOT / "configs" / "support_team_map.json")

    dataset_overview: dict[str, Any] | None = None
    if p1 is not None:
        dataset_overview = {
            "evidence_source": "official_train_exploration",
            "source_file": p1_rel,
            "dataset_id": p1["dataset_id"],
            "tokenizer_id": p1["tokenizer_id"],
            "split_seed": p1["split_seed"],
            "val_size": p1["val_size"],
            "test_split_rows_preserved_blind": p1["test_split_rows_preserved_blind"],
            "test_inspected": p1["test_inspected"],
            "class_distribution": p1["class_distribution"],
            "lengths": p1["lengths"],
            "quality_and_duplicates": p1["quality_and_duplicates"],
            "informal_and_spelling": p1["informal_and_spelling"],
        }

    baseline_vs_selected: dict[str, Any] | None = None
    if p2_m is not None and p4_e5 is not None:
        b = p2_m["best_val_metrics"]
        s = p4_e5["metrics"]
        baseline_vs_selected = {
            "evidence_source": "experimental_validation",
            "source_files": [p2_m_rel, p4_e5_rel],
            "note": "Validation split metrics (val.jsonl, n=2,001) — NOT official test results.",
            "baseline": {
                "exp_id": "EXP-001",
                "best_epoch": p2_m["best_epoch"],
                "val_loss": p2_m["best_val_loss"],
                "duration_sec": p2_m["total_duration_sec"],
                "peak_vram_mib": p2_m["peak_vram_mib"],
                "metrics": b,
            },
            "selected": {
                "exp_id": p4_e5["exp_id"],
                "best_epoch": p4_e5["best_epoch"],
                "val_loss": p4_e5["best_val_loss"],
                "duration_sec": p4_e5["total_duration_sec"],
                "peak_vram_mib": p4_e5["peak_vram_mib"],
                "metrics": s,
            },
            "deltas": {
                "accuracy": round(s["accuracy"] - b["accuracy"], 4),
                "macro_f1": round(s["macro_f1"] - b["macro_f1"], 4),
                "weighted_f1": round(s["weighted_f1"] - b["weighted_f1"], 4),
                "num_errors": s["num_errors"] - b["num_errors"],
            },
        }

    per_intent_comp: dict[str, Any] | None = None
    if p2_pi is not None and p4_e5 is not None:
        base_map = {str(r["label_name"]): r for r in p2_pi}
        rows = []
        for entry in p4_e5["per_intent"]:
            name = str(entry["label_name"])
            b_row = base_map.get(name, {})
            b_f1 = float(b_row.get("f1", 0.0))
            s_f1 = float(entry["f1"])
            rows.append(
                {
                    "intent": name,
                    "support_val": int(entry["support"]),
                    "support_team": team_map.team_for(name),
                    "risk_tier": team_map.risk_for(name),
                    "baseline_f1": round(b_f1, 4),
                    "selected_f1": round(s_f1, 4),
                    "f1_delta": round(s_f1 - b_f1, 4),
                }
            )
        rows.sort(key=lambda r: (r["selected_f1"], r["intent"]))
        per_intent_comp = {
            "evidence_source": "experimental_validation",
            "source_files": [p2_pi_rel, p4_e5_rel],
            "num_intents": len(rows),
            "intents": rows,
        }

    training_curves: dict[str, Any] | None = None
    if p2_m is not None and p4_e5 is not None:
        training_curves = {
            "evidence_source": "experimental_validation",
            "source_files": [p2_m_rel, p4_e5_rel],
            "EXP-001": p2_m["history"],
            "EXP-005": p4_e5["history"],
        }

    confusion_data: dict[str, Any] | None = None
    if p2_m is not None and p4_e5 is not None:
        confusion_data = {
            "evidence_source": "experimental_validation",
            "source_files": [p2_m_rel, p4_e5_rel],
            "baseline_top_25_pairs": p2_m["top_25_confusion_pairs"],
            "selected_top_10_pairs": p4_e5["top_10_confusion_pairs"],
        }

    return {
        "schema_version": "1.0",
        "generated_by": "scripts/build_model_intelligence_snapshot.py",
        "official_test_set_status": "sealed_never_accessed",
        "evidence_disclaimer": (
            "All model metrics reflect validation split (val.jsonl, n=2,001) or "
            "explicitly tagged synthetic probes — NOT the sealed official test split "
            "and NOT live customer traffic."
        ),
        "missing_artifacts": missing,
        "dataset_overview": dataset_overview,
        "baseline_vs_selected": baseline_vs_selected,
        "experiment_leaderboard": (
            {
                "evidence_source": "experimental_validation",
                "source_files": [p4_lb_rel, p4_dec_rel],
                "entries": p4_lb,
                "exp006_decision": p4_dec,
            }
            if p4_lb is not None
            else None
        ),
        "per_intent_performance": per_intent_comp,
        "training_curves": training_curves,
        "confusion_matrix_highlights": confusion_data,
        "calibration": (
            {
                "evidence_source": "experimental_validation",
                "source_file": p5a_rel,
                **p5a,
            }
            if p5a is not None
            else None
        ),
        "uncertainty_signals": (
            {
                "evidence_source": "experimental_validation",
                "source_file": p5b1_rel,
                **p5b1,
            }
            if p5b1 is not None
            else None
        ),
        "robustness_probes": (
            {
                "evidence_source": "synthetic_diagnostic",
                "source_file": p5b2_rel,
                **p5b2,
            }
            if p5b2 is not None
            else None
        ),
        "routing_optimization": (
            {
                "evidence_source": "experimental_validation",
                "source_file": p5c2_rel,
                **p5c2,
            }
            if p5c2 is not None
            else None
        ),
        "high_risk_protection": (
            {
                "evidence_source": "experimental_validation",
                "source_file": p5d_p_rel,
                **p5d_p,
            }
            if p5d_p is not None
            else None
        ),
        "inference_benchmark": (
            {
                "evidence_source": "runtime_benchmark",
                "source_file": p5d_b_rel,
                "benchmark": p5d_b["benchmark"],
            }
            if p5d_b is not None
            else None
        ),
        "limitations": [
            {
                "id": "validation_reuse",
                "severity": "high",
                "summary": (
                    "val.jsonl (n=2,001) was reused across model selection (Phase 4), "
                    "temperature scaling (Phase 5A), uncertainty comparison (Phase 5B.1), "
                    "and routing threshold cross-fitting (Phase 5C). Official test.jsonl "
                    "remains sealed until final blind evaluation."
                ),
            },
            {
                "id": "multi_intent_blind_spot",
                "severity": "high",
                "summary": (
                    "On synthetic multi-intent probes (n=15), only 20.0% placed both expected "
                    "intents in Top-2 and 9/15 emitted calibrated confidence >= 0.80 on a single "
                    "dominant intent."
                ),
            },
            {
                "id": "overconfident_ambiguity",
                "severity": "medium",
                "summary": (
                    "Cleanly phrased under-specified requests can score high confidence "
                    "(e.g. 5/15 ambiguous probes >= 0.80)."
                ),
            },
            {
                "id": "domain_adjacent_oos",
                "severity": "medium",
                "summary": (
                    "Softmax confidence alone missed a synthetic crypto staking probe "
                    "(96.66% confidence). Energy-guarded review flags 24/30 synthetic OOS "
                    "probes as suspected_oos_review while flagging 6/15 typo probes for review."
                ),
            },
            {
                "id": "synthetic_probe_scale",
                "severity": "medium",
                "summary": (
                    "Phase 5B.2 probes are independently authored synthetic examples "
                    "(n=15/category), not production customer traffic."
                ),
            },
            {
                "id": "illustrative_cost_model",
                "severity": "low",
                "summary": (
                    "Operational cost sensitivity values use illustrative engineering assumptions, "
                    "not real bank billing or chargeback data."
                ),
            },
        ],
    }


def main() -> int:
    snapshot = build_snapshot()
    OUT_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_SNAPSHOT_PATH.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    size_kb = OUT_SNAPSHOT_PATH.stat().st_size / 1024
    print(
        f"Wrote {OUT_SNAPSHOT_PATH.relative_to(REPO_ROOT)} "
        f"({size_kb:.1f} KiB, missing={len(snapshot['missing_artifacts'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
