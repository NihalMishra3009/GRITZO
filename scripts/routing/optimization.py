"""Cross-fitted routing policy optimization and illustrative operational cost model.

Key principles (Phase 5C.2):
- Thresholds are selected strictly inside each training fold (4/5 of ``val.jsonl``)
  and evaluated strictly on the held-out fold (1/5) to avoid in-sample optimism.
- Suspected out-of-scope messages are routed to ``suspected_oos_review``
  (clarification or manual review), never outright customer rejection.
- Intent-level and support-team-level routing accuracy are reported separately.
- Unit costs in ``OperationalCostConfig`` are *illustrative* assumptions for
  sensitivity analysis, not actual bank financial figures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .support_teams import SupportTeamMap

POLICY_FAMILIES = ("always_route", "confidence_only", "confidence_margin", "energy_guarded")

DEFAULT_RISK_MULTIPLIERS: dict[str, float] = {
    "low": 1.0,
    "medium": 1.5,
    "high": 2.5,
}


@dataclass(frozen=True)
class OperationalCostConfig:
    """Illustrative per-query unit costs for policy trade-off sensitivity analysis."""

    auto_handle_cost: float = 1.0
    manual_review_cost: float = 10.0
    wrong_auto_base_cost: float = 50.0
    oos_false_accept_cost: float = 80.0
    risk_multipliers: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RISK_MULTIPLIERS)
    )

    def __post_init__(self) -> None:
        for name in (
            "auto_handle_cost",
            "manual_review_cost",
            "wrong_auto_base_cost",
            "oos_false_accept_cost",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative.")


def predict_policy_masks(
    policy_family: str,
    *,
    msp: np.ndarray,
    margin: np.ndarray,
    energy: np.ndarray,
    thresholds: dict[str, float | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(is_auto, is_suspected_oos_review)`` boolean masks."""
    n = len(msp)
    if policy_family == "always_route":
        return np.ones(n, dtype=bool), np.zeros(n, dtype=bool)

    tau_msp = float(thresholds["tau_msp"])  # type: ignore[arg-type]
    if policy_family == "confidence_only":
        return msp >= tau_msp, np.zeros(n, dtype=bool)

    tau_margin = float(thresholds["tau_margin"])  # type: ignore[arg-type]
    if policy_family == "confidence_margin":
        return (msp >= tau_msp) & (margin >= tau_margin), np.zeros(n, dtype=bool)

    if policy_family == "energy_guarded":
        tau_energy = float(thresholds["tau_energy"])  # type: ignore[arg-type]
        is_oos = energy >= tau_energy
        is_auto = (~is_oos) & (msp >= tau_msp) & (margin >= tau_margin)
        return is_auto, is_oos

    raise ValueError(f"Unknown policy_family '{policy_family}'.")


def fit_thresholds_for_target(
    policy_family: str,
    *,
    msp: np.ndarray,
    margin: np.ndarray,
    energy: np.ndarray,
    intent_correct: np.ndarray,
    target_accuracy: float,
    energy_quantile: float = 0.98,
    min_auto_count: int = 20,
) -> dict[str, Any]:
    """Maximize automation coverage on ``fit`` subset subject to accuracy >= target."""
    if not 0.0 < target_accuracy <= 1.0:
        raise ValueError(f"target_accuracy must be in (0, 1], got {target_accuracy}")
    if not 0.5 < energy_quantile < 1.0:
        raise ValueError(f"energy_quantile must be in (0.5, 1), got {energy_quantile}")

    n = len(msp)
    effective_min = min(min_auto_count, max(1, n // 10))
    if policy_family == "always_route":
        return {
            "tau_msp": None,
            "tau_margin": None,
            "tau_energy": None,
            "fit_target_achieved": bool(float(intent_correct.mean()) >= target_accuracy),
            "fit_auto_coverage": 1.0,
            "fit_auto_accuracy": round(float(intent_correct.mean()), 4),
        }

    is_oos_fit = np.zeros(n, dtype=bool)
    tau_energy: float | None = None
    if policy_family == "energy_guarded":
        tau_energy = float(np.quantile(energy, energy_quantile))
        is_oos_fit = energy >= tau_energy

    msp_grid = (
        np.arange(0.50, 0.996, 0.005)
        if policy_family == "confidence_only"
        else np.arange(0.50, 0.991, 0.015)
    )
    margin_grid = [0.0] if policy_family == "confidence_only" else np.arange(0.05, 0.981, 0.025)

    best_feasible: tuple[int, float, float, float] | None = None
    best_fallback: tuple[float, int, float, float] | None = None

    for t_msp in msp_grid:
        msp_ok = (~is_oos_fit) & (msp >= t_msp)
        for t_mrg in margin_grid:
            mask = msp_ok if policy_family == "confidence_only" else (msp_ok & (margin >= t_mrg))
            cnt = int(mask.sum())
            if cnt < effective_min:
                continue
            acc = float(intent_correct[mask].mean())
            if acc >= target_accuracy:
                cand = (cnt, acc, float(t_msp), float(t_mrg))
                if best_feasible is None or cand > best_feasible:
                    best_feasible = cand
            fb = (acc, cnt, float(t_msp), float(t_mrg))
            if best_fallback is None or fb > best_fallback:
                best_fallback = fb

    if best_feasible is not None:
        cnt, acc, t_msp_best, t_mrg_best = best_feasible
        achieved = True
    elif best_fallback is not None:
        acc, cnt, t_msp_best, t_mrg_best = best_fallback
        achieved = False
    else:
        return {
            "tau_msp": 0.995,
            "tau_margin": None if policy_family == "confidence_only" else 0.98,
            "tau_energy": round(tau_energy, 4) if tau_energy is not None else None,
            "fit_target_achieved": False,
            "fit_auto_coverage": 0.0,
            "fit_auto_accuracy": None,
        }

    return {
        "tau_msp": round(t_msp_best, 4),
        "tau_margin": None if policy_family == "confidence_only" else round(t_mrg_best, 4),
        "tau_energy": round(tau_energy, 4) if tau_energy is not None else None,
        "fit_target_achieved": achieved,
        "fit_auto_coverage": round(cnt / n, 4),
        "fit_auto_accuracy": round(acc, 4),
    }


def compute_cost_per_1000(
    *,
    is_auto: np.ndarray,
    intent_correct: np.ndarray,
    risk_tiers: list[str],
    cost_cfg: OperationalCostConfig,
) -> float:
    """Compute illustrative operational cost per 1,000 in-distribution queries."""
    n = len(is_auto)
    if n == 0:
        raise ValueError("Cannot compute cost on empty array.")
    total = 0.0
    for i in range(n):
        if is_auto[i]:
            total += cost_cfg.auto_handle_cost
            if not intent_correct[i]:
                mult = cost_cfg.risk_multipliers[risk_tiers[i]]
                total += cost_cfg.wrong_auto_base_cost * mult
        else:
            total += cost_cfg.manual_review_cost
    return round(total * (1000.0 / n), 2)


def evaluate_policy_masks(
    *,
    is_auto: np.ndarray,
    is_suspected_oos_review: np.ndarray,
    intent_correct: np.ndarray,
    team_correct: np.ndarray,
    risk_tiers: list[str],
    cost_cfg: OperationalCostConfig,
) -> dict[str, Any]:
    """Compute separate intent-level and support-team-level routing metrics."""
    n = len(is_auto)
    auto_cnt = int(is_auto.sum())
    oos_cnt = int(is_suspected_oos_review.sum())
    review_cnt = n - auto_cnt
    low_conf_review_cnt = review_cnt - oos_cnt

    total_intent_err = int((~intent_correct).sum())
    total_team_err = int((~team_correct).sum())
    res_intent_err = int((is_auto & (~intent_correct)).sum())
    res_team_err = int((is_auto & (~team_correct)).sum())
    high_risk_res_err = sum(
        1 for i in range(n) if is_auto[i] and (not intent_correct[i]) and risk_tiers[i] == "high"
    )

    return {
        "n_samples": n,
        "auto_count": auto_cnt,
        "auto_coverage": round(auto_cnt / n, 4),
        "human_workload_count": review_cnt,
        "human_workload_rate": round(review_cnt / n, 4),
        "low_conf_review_count": low_conf_review_cnt,
        "suspected_oos_review_count": oos_cnt,
        "id_suspected_oos_review_rate": round(oos_cnt / n, 4),
        "auto_intent_accuracy": (
            round(float(intent_correct[is_auto].mean()), 4) if auto_cnt > 0 else None
        ),
        "auto_team_accuracy": (
            round(float(team_correct[is_auto].mean()), 4) if auto_cnt > 0 else None
        ),
        "residual_intent_errors": res_intent_err,
        "residual_team_errors": res_team_err,
        "high_risk_residual_intent_errors": high_risk_res_err,
        "intent_error_interception_rate": (
            round((total_intent_err - res_intent_err) / total_intent_err, 4)
            if total_intent_err > 0
            else None
        ),
        "team_error_interception_rate": (
            round((total_team_err - res_team_err) / total_team_err, 4)
            if total_team_err > 0
            else None
        ),
        "illustrative_cost_per_1000": compute_cost_per_1000(
            is_auto=is_auto,
            intent_correct=intent_correct,
            risk_tiers=risk_tiers,
            cost_cfg=cost_cfg,
        ),
    }


def cross_fit_optimize_policy(
    policy_family: str,
    *,
    msp: np.ndarray,
    margin: np.ndarray,
    energy: np.ndarray,
    y_true_ids: np.ndarray,
    pred_intents: list[str],
    true_intents: list[str],
    team_map: SupportTeamMap,
    target_accuracy: float,
    cost_cfg: OperationalCostConfig,
    n_splits: int = 5,
    seed: int = 42,
    energy_quantile: float = 0.98,
) -> dict[str, Any]:
    """Run stratified cross-fitting: fit thresholds on 4/5, evaluate on held-out 1/5."""
    from sklearn.model_selection import StratifiedKFold

    intent_correct = np.array(
        [p == t for p, t in zip(pred_intents, true_intents, strict=True)], dtype=bool
    )
    team_correct = np.array(
        [
            team_map.team_for(p) == team_map.team_for(t)
            for p, t in zip(pred_intents, true_intents, strict=True)
        ],
        dtype=bool,
    )
    risk_tiers = [team_map.risk_for(t) for t in true_intents]

    n = len(msp)
    oof_auto = np.zeros(n, dtype=bool)
    oof_oos = np.zeros(n, dtype=bool)
    fold_thresholds: list[dict[str, Any]] = []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, eval_idx in skf.split(np.zeros(n), y_true_ids):
        fit_res = fit_thresholds_for_target(
            policy_family,
            msp=msp[fit_idx],
            margin=margin[fit_idx],
            energy=energy[fit_idx],
            intent_correct=intent_correct[fit_idx],
            target_accuracy=target_accuracy,
            energy_quantile=energy_quantile,
        )
        fold_thresholds.append(fit_res)
        auto_eval, oos_eval = predict_policy_masks(
            policy_family,
            msp=msp[eval_idx],
            margin=margin[eval_idx],
            energy=energy[eval_idx],
            thresholds=fit_res,
        )
        oof_auto[eval_idx] = auto_eval
        oof_oos[eval_idx] = oos_eval

    oof_metrics = evaluate_policy_masks(
        is_auto=oof_auto,
        is_suspected_oos_review=oof_oos,
        intent_correct=intent_correct,
        team_correct=team_correct,
        risk_tiers=risk_tiers,
        cost_cfg=cost_cfg,
    )
    mean_thr: dict[str, float | None] = {}
    for key in ("tau_msp", "tau_margin", "tau_energy"):
        vals = [f[key] for f in fold_thresholds if f[key] is not None]
        mean_thr[key] = round(float(np.mean(vals)), 4) if vals else None

    return {
        "policy_family": policy_family,
        "target_accuracy": target_accuracy,
        "energy_quantile": energy_quantile if policy_family == "energy_guarded" else None,
        "oof_metrics": oof_metrics,
        "mean_fold_thresholds": mean_thr,
        "fit_target_achieved_folds": sum(1 for f in fold_thresholds if f["fit_target_achieved"]),
        "n_splits": n_splits,
        "oof_auto_mask": oof_auto,
        "oof_oos_mask": oof_oos,
    }


def run_cost_sensitivity(
    policy_runs: list[dict[str, Any]],
    *,
    intent_correct: np.ndarray,
    risk_tiers: list[str],
    wrong_auto_costs: tuple[float, ...] = (20.0, 50.0, 100.0, 200.0),
    review_costs: tuple[float, ...] = (5.0, 10.0, 20.0),
) -> list[dict[str, Any]]:
    """Evaluate illustrative cost per 1,000 ID queries across cost assumptions."""
    scenarios: list[dict[str, Any]] = []
    for r_cost in review_costs:
        for w_cost in wrong_auto_costs:
            cfg = OperationalCostConfig(
                auto_handle_cost=1.0,
                manual_review_cost=r_cost,
                wrong_auto_base_cost=w_cost,
            )
            row_costs: dict[str, float] = {}
            for run in policy_runs:
                tgt_pct = f"{int(round(run['target_accuracy'] * 1000)) / 10:g}"
                label = (
                    "always_route"
                    if run["policy_family"] == "always_route"
                    else f"{run['policy_family']}@{tgt_pct}"
                )
                row_costs[label] = compute_cost_per_1000(
                    is_auto=run["oof_auto_mask"],
                    intent_correct=intent_correct,
                    risk_tiers=risk_tiers,
                    cost_cfg=cfg,
                )
            best_policy = min(row_costs, key=lambda k: row_costs[k])
            scenarios.append(
                {
                    "manual_review_cost": r_cost,
                    "wrong_auto_base_cost": w_cost,
                    "ratio_wrong_to_review": round(w_cost / r_cost, 2),
                    "best_policy": best_policy,
                    "best_cost_per_1000": row_costs[best_policy],
                    "costs": row_costs,
                }
            )
    return scenarios
