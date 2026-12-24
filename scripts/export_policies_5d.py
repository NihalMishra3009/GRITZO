"""Phase 5D: audit optimizer/runtime parity, export policies & evaluate risk overrides.

Exports three reproducible **full-fit** runtime policy JSONs fitted strictly on
development validation data (``val.jsonl``, ``EXP-005`` + ``CAL-001``):
- ``configs/policy_efficiency_975.json`` (target 97.5%)
- ``configs/policy_balanced_980.json`` (target 98.0%, proposed default)
- ``configs/policy_strict_990.json`` (target 99.0%)

Also evaluates stricter risk-specific thresholds for ``high``-risk banking
intents and asserts 100% parity between ``optimization.predict_policy_masks``
and ``policy.route_batch``. Official ``test.jsonl`` is never accessed.
"""

from __future__ import annotations

import json
import sys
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
    fit_thresholds_for_target,
    load_support_team_map,
    predict_policy_masks,
    route_batch,
)
from training.data import load_train_val_records  # noqa: E402
from uncertainty import calibrated_max_prob, energy_score, top1_top2_margin  # noqa: E402

CAL_PARAMS_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"
TEAM_MAP_PATH = SCRIPT_DIR.parent / "configs" / "support_team_map.json"
POLICY_SPECS = (
    ("POLICY-EFFICIENCY-975", "policy_efficiency_975.json", 0.975, False),
    ("POLICY-BALANCED-980", "policy_balanced_980.json", 0.980, True),
    ("POLICY-STRICT-990", "policy_strict_990.json", 0.990, False),
)


def _evaluate_runtime_config(
    val_logits: np.ndarray,
    id2label: dict[int, str],
    true_intents: list[str],
    team_map: Any,
    cfg: RoutingPolicyConfig,
) -> tuple[dict[str, Any], list[Any]]:
    decisions = route_batch(val_logits, id2label, cfg, team_map=team_map)
    n = len(decisions)
    is_auto = np.array([d.action == RoutingAction.AUTO_HANDLE for d in decisions], dtype=bool)
    is_oos = np.array(
        [d.action == RoutingAction.SUSPECTED_OOS_REVIEW for d in decisions], dtype=bool
    )
    int_ok = np.array(
        [d.predicted_intent == t for d, t in zip(decisions, true_intents, strict=True)],
        dtype=bool,
    )
    team_ok = np.array(
        [
            team_map.team_for(d.predicted_intent) == team_map.team_for(t)
            for d, t in zip(decisions, true_intents, strict=True)
        ],
        dtype=bool,
    )
    high_risk_true = np.array([team_map.risk_for(t) == "high" for t in true_intents], dtype=bool)
    high_risk_pred = np.array(
        [team_map.risk_for(d.predicted_intent) == "high" for d in decisions], dtype=bool
    )

    auto_cnt = int(is_auto.sum())
    res_int = int((is_auto & (~int_ok)).sum())
    res_team = int((is_auto & (~team_ok)).sum())
    hr_res_int = int((is_auto & (~int_ok) & high_risk_true).sum())
    hr_auto_cnt = int((is_auto & high_risk_pred).sum())
    return (
        {
            "auto_coverage": round(auto_cnt / n, 4),
            "human_workload_rate": round((n - auto_cnt) / n, 4),
            "suspected_oos_review_count": int(is_oos.sum()),
            "auto_intent_accuracy": round(float(int_ok[is_auto].mean()), 4) if auto_cnt else None,
            "auto_team_accuracy": round(float(team_ok[is_auto].mean()), 4) if auto_cnt else None,
            "residual_intent_errors": res_int,
            "residual_team_errors": res_team,
            "high_risk_residual_intent_errors": hr_res_int,
            "high_risk_pred_auto_count": hr_auto_cnt,
            "high_risk_review_overrides": sum(
                1 for d in decisions if d.reason_code == "high_risk_stricter_review"
            ),
        },
        decisions,
    )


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
    true_intents = [id2label[int(c)] for c in y_true_ids]
    intent_correct = pred_ids == y_true_ids

    exported: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []
    balanced_cfg: RoutingPolicyConfig | None = None

    for policy_id, filename, target, is_default in POLICY_SPECS:
        fit = fit_thresholds_for_target(
            "energy_guarded",
            msp=msp,
            margin=margin,
            energy=energy,
            intent_correct=intent_correct,
            target_accuracy=target,
            energy_quantile=0.98,
        )
        cfg = RoutingPolicyConfig(
            policy_id=policy_id,
            temperature=temperature,
            oos_energy_threshold=float(fit["tau_energy"]),
            auto_min_msp=float(fit["tau_msp"]),
            auto_min_margin=float(fit["tau_margin"]),
            clarify_min_msp=0.55,
            clarify_min_margin=0.25,
            top_k=3,
            fit_scope="dev_val_full_fit",
            notes=(
                f"Full-fit on val.jsonl for target {target * 100:.1f}% "
                f"(energy guardrail at val q98)."
                + (" Proposed default runtime policy." if is_default else "")
            ),
        )
        out_path = SCRIPT_DIR.parent / "configs" / filename
        cfg.save(out_path)
        if is_default:
            balanced_cfg = cfg

        # Assert exact parity between optimizer mask logic and runtime route_batch.
        opt_auto, opt_oos = predict_policy_masks(
            "energy_guarded",
            msp=msp,
            margin=margin,
            energy=energy,
            thresholds={
                "tau_msp": cfg.auto_min_msp,
                "tau_margin": cfg.auto_min_margin,
                "tau_energy": cfg.oos_energy_threshold,
            },
        )
        rt_metrics, decisions = _evaluate_runtime_config(
            val_logits, id2label, true_intents, team_map, cfg
        )
        rt_auto = np.array([d.action == RoutingAction.AUTO_HANDLE for d in decisions], dtype=bool)
        rt_oos = np.array(
            [d.action == RoutingAction.SUSPECTED_OOS_REVIEW for d in decisions], dtype=bool
        )
        auto_mismatch = int(np.sum(opt_auto != rt_auto))
        oos_mismatch = int(np.sum(opt_oos != rt_oos))
        if auto_mismatch != 0 or oos_mismatch != 0:
            raise RuntimeError(
                f"Optimizer/runtime parity mismatch for {policy_id}: "
                f"auto={auto_mismatch}, oos={oos_mismatch}"
            )
        parity_checks.append(
            {
                "policy_id": policy_id,
                "rows_checked": len(val_rows),
                "auto_mismatches": auto_mismatch,
                "oos_mismatches": oos_mismatch,
            }
        )
        exported.append(
            {
                "policy_id": policy_id,
                "file": f"configs/{filename}",
                "is_default": is_default,
                "target_accuracy": target,
                "fit_scope": "dev_val_full_fit",
                "config": cfg.to_dict(),
                "full_fit_val_metrics": rt_metrics,
            }
        )

    # Risk-specific stricter threshold sweep on Balanced (98%) policy.
    assert balanced_cfg is not None
    risk_sweep_specs: list[tuple[str, float | None, float | None]] = [
        ("uniform_balanced_980", None, None),
        ("high_risk_msp95_mrg90", 0.95, 0.90),
        ("high_risk_msp97_mrg94", 0.97, 0.94),
        ("high_risk_msp985_mrg97", 0.985, 0.97),
    ]
    risk_sweep: list[dict[str, Any]] = []
    for label, hr_msp, hr_mrg in risk_sweep_specs:
        rcfg = RoutingPolicyConfig(
            **{
                **balanced_cfg.to_dict(),
                "policy_id": f"{balanced_cfg.policy_id}-{label}",
                "high_risk_auto_min_msp": hr_msp,
                "high_risk_auto_min_margin": hr_mrg,
            }
        )
        rmetrics, _ = _evaluate_runtime_config(val_logits, id2label, true_intents, team_map, rcfg)
        risk_sweep.append(
            {
                "label": label,
                "high_risk_auto_min_msp": hr_msp,
                "high_risk_auto_min_margin": hr_mrg,
                "metrics": rmetrics,
            }
        )

    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5d"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": cal_params["selected_experiment_id"],
        "temperature_used": temperature,
        "test_set_accessed": False,
        "disclosure": (
            "Exported JSONs are FULL-FIT on val.jsonl for runtime use. "
            "Refer to Phase 5C.2 5-fold cross-fitted metrics for unbiased generalization estimates."
        ),
        "parity_checks": parity_checks,
        "exported_policies": exported,
        "high_risk_override_sweep_on_balanced": risk_sweep,
    }
    (out_dir / "policy_export_and_risk_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print("Phase 5D policy export & parity audit complete (0 mismatches):")
    for e in exported:
        m = e["full_fit_val_metrics"]
        dtag = " [DEFAULT]" if e["is_default"] else ""
        print(
            f"  {e['policy_id']:<22}{dtag:<10} cov={m['auto_coverage']:.3f} | "
            f"int_acc={m['auto_intent_accuracy']:.4f} | team_acc={m['auto_team_accuracy']:.4f} | "
            f"hr_res={m['high_risk_residual_intent_errors']}"
        )
    print("  High-risk override trade-off on Balanced (98%):")
    for row in risk_sweep:
        m = row["metrics"]
        print(
            f"    {row['label']:<24} cov={m['auto_coverage']:.3f} | "
            f"int_acc={m['auto_intent_accuracy']:.4f} | team_acc={m['auto_team_accuracy']:.4f} | "
            f"hr_res={m['high_risk_residual_intent_errors']} | "
            f"hr_overrides={m['high_risk_review_overrides']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
