"""Phase 5E controlled evaluation: semantic relevance & OOS hardening.

Compares lightweight training-only semantic relevance signals from:
- Fine-tuned ``EXP-005`` DistilBERT encoder (masked mean-pooled last hidden state)
- Frozen pretrained ``distilbert/distilbert-base-uncased`` encoder (mean-pooled)
- Word + char-ngram TF-IDF baseline (``TfidfRelevanceScorer``)

Loads one model in memory at a time for tight host RAM. Reuses ``EXP-005``,
``CAL-001``, ``POLICY-BALANCED-980``, and cached ``val_logits.npy``.
NEVER accesses ``data/splits/test.jsonl``, never modifies weights, and never
fits thresholds on ``probes_eval_5e.jsonl``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402

load_workspace_env()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from calibration import softmax_with_temperature  # noqa: E402
from relevance import (  # noqa: E402
    TfidfRelevanceScorer,
    domain_centroid_similarity,
    fit_domain_centroid,
    fit_intent_prototypes,
    knn_mean_similarity,
    l2_normalize,
    oos_score_from_similarity,
    prototype_max_similarity,
    prototype_predicted_similarity,
)
from relevance.embeddings import extract_or_load_embeddings  # noqa: E402
from relevance.plots import CATEGORY_ORDER, generate_phase5e_plots  # noqa: E402
from routing import (  # noqa: E402
    RoutingAction,
    RoutingPolicyConfig,
    load_support_team_map,
    route_batch,
)
from training.data import load_label_map  # noqa: E402
from uncertainty import calibrated_max_prob, energy_score, top1_top2_margin  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_EXP = "exp005_e8_lr5e5"
POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
TEAM_MAP_PATH = REPO_ROOT / "configs" / "support_team_map.json"
DEV_PROBES_PATH = REPO_ROOT / "configs" / "probes_dev_5e.jsonl"
EVAL_PROBES_PATH = REPO_ROOT / "configs" / "probes_eval_5e.jsonl"
VAL_LOGITS_PATH = REPO_ROOT / "outputs" / "phase5a" / "calibration" / "val_logits.npy"

OOS_CATEGORIES = {"unrelated_everyday", "banking_word_unrelated", "unsupported_financial"}
ID_CATEGORIES = {"legit_short_banking", "informal_typo_abbrev", "clear_supported_banking"}
TOP_COMPARE = ("pt_knn_k5", "pt_proto_max", "pt_domain", "ft_proto_pred", "ft_knn_k5", "tfidf_k5")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _binary_metrics(oos_scores: np.ndarray, y_oos: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_oos, dtype=int)
    s = np.asarray(oos_scores, dtype=np.float64)
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
    }


def _compute_signal_banks(
    *,
    ft: dict[str, np.ndarray],
    pt: dict[str, np.ndarray],
    split_texts: dict[str, list[str]],
    train_labels: np.ndarray,
    preds: dict[str, np.ndarray],
    num_classes: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    signals: dict[str, dict[str, np.ndarray]] = {}
    overhead_ms: dict[str, float] = {}
    splits = ("val", "dev", "eval")

    for prefix, bank in (("ft", ft), ("pt", pt)):
        train_n = l2_normalize(bank["train"])
        protos = fit_intent_prototypes(bank["train"], train_labels, num_classes=num_classes)
        dom = fit_domain_centroid(bank["train"])
        signals[f"{prefix}_proto_max"] = {
            s: prototype_max_similarity(bank[s], protos) for s in splits
        }
        signals[f"{prefix}_proto_pred"] = {
            s: prototype_predicted_similarity(bank[s], protos, preds[s]) for s in splits
        }
        signals[f"{prefix}_knn_k5"] = {
            s: knn_mean_similarity(bank[s], train_n, k=5) for s in splits
        }
        signals[f"{prefix}_knn_k1"] = {
            s: knn_mean_similarity(bank[s], train_n, k=1) for s in splits
        }
        signals[f"{prefix}_domain"] = {s: domain_centroid_similarity(bank[s], dom) for s in splits}
        if prefix == "ft":
            ft_protos = protos
        else:
            pt_train_n, pt_dom = train_n, dom

    tfidf = TfidfRelevanceScorer().fit(split_texts["train"])
    signals["tfidf_k1"] = {s: tfidf.score_topk_mean(split_texts[s], k=1) for s in splits}
    signals["tfidf_k5"] = {s: tfidf.score_topk_mean(split_texts[s], k=5) for s in splits}

    n_rep = 200
    for label, fn in (
        (
            "proto_max_single_ms",
            lambda i: prototype_max_similarity(ft["eval"][i : i + 1], ft_protos),
        ),
        ("knn_k5_single_ms", lambda i: knn_mean_similarity(pt["eval"][i : i + 1], pt_train_n, k=5)),
        ("domain_single_ms", lambda i: domain_centroid_similarity(pt["eval"][i : i + 1], pt_dom)),
    ):
        t0 = time.perf_counter()
        for idx in range(n_rep):
            fn(idx % 16)
        overhead_ms[label] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 4)
    t0 = time.perf_counter()
    for idx in range(50):
        tfidf.score_topk_mean([split_texts["eval"][idx % 16]], k=5)
    overhead_ms["tfidf_k5_single_ms"] = round((time.perf_counter() - t0) * 1000.0 / 50, 4)
    return signals, overhead_ms


def _eval_guarded_policy(
    *,
    name: str,
    val_base_actions: np.ndarray,
    eval_base_actions: np.ndarray,
    val_extra_flag: np.ndarray | None,
    eval_extra_flag: np.ndarray | None,
    val_preds: np.ndarray,
    val_labels: np.ndarray,
    val_teams_pred: np.ndarray,
    val_teams_true: np.ndarray,
    val_risks: np.ndarray,
    eval_cats: np.ndarray,
) -> dict[str, Any]:
    base_auto_val = val_base_actions == RoutingAction.AUTO_HANDLE.value
    auto_val = base_auto_val & (~val_extra_flag) if val_extra_flag is not None else base_auto_val
    auto_eval = eval_base_actions == RoutingAction.AUTO_HANDLE.value
    if eval_extra_flag is not None:
        auto_eval = auto_eval & (~eval_extra_flag)
    n_auto = int(auto_val.sum())
    oos = np.isin(eval_cats, list(OOS_CATEGORIES))
    id_m = np.isin(eval_cats, list(ID_CATEGORIES))
    return {
        "policy": name,
        "val_auto_coverage": round(n_auto / len(val_labels), 4),
        "val_auto_count": n_auto,
        "val_auto_intent_accuracy": round(
            float((val_preds[auto_val] == val_labels[auto_val]).mean()) if n_auto else 0.0, 4
        ),
        "val_auto_team_accuracy": round(
            float((val_teams_pred[auto_val] == val_teams_true[auto_val]).mean()) if n_auto else 0.0,
            4,
        ),
        "val_high_risk_residual_errors": int(
            np.sum(auto_val & (val_risks == "high") & (val_preds != val_labels))
        ),
        "val_newly_flagged_from_auto": int(np.sum(base_auto_val & val_extra_flag))
        if val_extra_flag is not None
        else 0,
        "val_extra_flag_rate": round(float(val_extra_flag.mean()), 4)
        if val_extra_flag is not None
        else 0.0,
        "eval_oos_far": round(float(auto_eval[oos].mean()), 4),
        "eval_oos_auto_count": int(auto_eval[oos].sum()),
        "eval_unrel_far": round(float(auto_eval[eval_cats == "unrelated_everyday"].mean()), 4),
        "eval_trap_far": round(float(auto_eval[eval_cats == "banking_word_unrelated"].mean()), 4),
        "eval_unsup_far": round(float(auto_eval[eval_cats == "unsupported_financial"].mean()), 4),
        "eval_id_false_review_rate": round(float((~auto_eval[id_m]).mean()), 4),
        "eval_lshort_false_review_rate": round(
            float((~auto_eval[eval_cats == "legit_short_banking"]).mean()), 4
        ),
        "eval_typo_false_review_rate": round(
            float((~auto_eval[eval_cats == "informal_typo_abbrev"]).mean()), 4
        ),
        "eval_ambig_auto_accept_rate": round(
            float(auto_eval[eval_cats == "ambiguous_or_multi"].mean()), 4
        ),
        "eval_short_auto_accept_rate": round(
            float(auto_eval[eval_cats == "short_insufficient"].mean()), 4
        ),
    }


def _collect_probe_diagnostics(
    *,
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    dev_decisions: list[Any],
    eval_decisions: list[Any],
    rel_signals: dict[str, dict[str, np.ndarray]],
    thr_q02: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dev_reg: list[dict[str, Any]] = []
    for i, row in enumerate(dev_rows):
        if row["source"] != "manual_regression" and row["category"] != "banking_word_unrelated":
            continue
        d = dev_decisions[i]
        dev_reg.append(
            {
                "probe_id": row["probe_id"],
                "source": row["source"],
                "category": row["category"],
                "text": row["text"],
                "expected_behavior": row["expected_behavior"],
                "base_action": d.action.value,
                "pred_intent": d.predicted_intent,
                "cal_conf": round(d.calibrated_confidence, 4),
                "energy": round(d.energy, 3),
                "scores": {k: round(float(rel_signals[k]["dev"][i]), 4) for k in TOP_COMPARE},
                "flagged_q02": {
                    k: bool(rel_signals[k]["dev"][i] < thr_q02[k]) for k in TOP_COMPARE
                },
            }
        )

    eval_fail: list[dict[str, Any]] = []
    for i, row in enumerate(eval_rows):
        d = eval_decisions[i]
        if d.action != RoutingAction.AUTO_HANDLE:
            continue
        pt_f = bool(rel_signals["pt_knn_k5"]["eval"][i] < thr_q02["pt_knn_k5"])
        ft_f = bool(rel_signals["ft_knn_k5"]["eval"][i] < thr_q02["ft_knn_k5"])
        tf_f = bool(rel_signals["tfidf_k5"]["eval"][i] < thr_q02["tfidf_k5"])
        if row["category"] in OOS_CATEGORIES:
            ftype = "base_oos_false_accept"
        elif row["category"] in ID_CATEGORIES and (pt_f or ft_f):
            ftype = "guardrail_id_false_flag"
        else:
            continue
        eval_fail.append(
            {
                "type": ftype,
                "probe_id": row["probe_id"],
                "category": row["category"],
                "text": row["text"],
                "pred_intent": d.predicted_intent,
                "cal_conf": round(d.calibrated_confidence, 4),
                "energy": round(d.energy, 3),
                "pt_knn_k5_flagged_q02": pt_f,
                "ft_knn_k5_flagged_q02": ft_f,
                "tfidf_k5_flagged_q02": tf_f,
            }
        )
    return dev_reg, eval_fail


def main() -> int:
    paths = get_storage_paths()
    data_dir = paths["INTENTFIT_DATA_DIR"] / "splits"
    ckpt_dir = paths["INTENTFIT_CHECKPOINTS_DIR"] / DEFAULT_EXP / "best"
    out_dir = REPO_ROOT / "outputs" / "phase5e"
    out_dir.mkdir(parents=True, exist_ok=True)

    id2label, label2id = load_label_map(data_dir / "label_map.json")
    team_map = load_support_team_map(TEAM_MAP_PATH, expected_intents=set(id2label.values()))
    policy = RoutingPolicyConfig.load(POLICY_PATH)

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")
    dev_rows = _load_jsonl(DEV_PROBES_PATH)
    eval_rows = _load_jsonl(EVAL_PROBES_PATH)
    split_texts = {
        "train": [r["text"] for r in train_rows],
        "val": [r["text"] for r in val_rows],
        "dev": [r["text"] for r in dev_rows],
        "eval": [r["text"] for r in eval_rows],
    }
    train_labels = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    val_labels = np.array([int(r["label"]) for r in val_rows], dtype=np.int64)

    ft_data, pt_data, latency_info = extract_or_load_embeddings(
        cache_dir=out_dir / "embeddings", split_texts=split_texts, ckpt_dir=ckpt_dir
    )
    logits = {
        "val": np.load(VAL_LOGITS_PATH),
        "dev": ft_data["dev_logits"],
        "eval": ft_data["eval_logits"],
    }
    probs = {s: softmax_with_temperature(lg, policy.temperature) for s, lg in logits.items()}
    preds = {s: np.argmax(pr, axis=1) for s, pr in probs.items()}
    decisions = {
        s: route_batch(lg, id2label, policy, team_map=team_map) for s, lg in logits.items()
    }
    val_base = np.array([d.action.value for d in decisions["val"]])
    eval_base = np.array([d.action.value for d in decisions["eval"]])
    val_teams_pred = np.array([team_map.team_for(id2label[int(p)]) for p in preds["val"]])
    val_teams_true = np.array([team_map.team_for(id2label[int(y)]) for y in val_labels])
    val_risks = np.array([team_map.risk_for(id2label[int(p)]) for p in preds["val"]])
    eval_cats = np.array([r["category"] for r in eval_rows])
    dev_cats = np.array([r["category"] for r in dev_rows])

    rel_signals, overhead_ms = _compute_signal_banks(
        ft=ft_data,
        pt=pt_data,
        split_texts=split_texts,
        train_labels=train_labels,
        preds=preds,
        num_classes=len(label2id),
    )
    all_oos = {
        "msp_unc": {s: 1.0 - calibrated_max_prob(pr) for s, pr in probs.items()},
        "margin_unc": {s: 1.0 - top1_top2_margin(pr) for s, pr in probs.items()},
        "energy": {s: energy_score(lg, temperature=policy.temperature) for s, lg in logits.items()},
        **{
            k: {s: oos_score_from_similarity(v) for s, v in sp.items()}
            for k, sp in rel_signals.items()
        },
    }

    oos_m = np.isin(eval_cats, list(OOS_CATEGORIES))
    trap_m = eval_cats == "banking_word_unrelated"
    id_m = np.isin(eval_cats, list(ID_CATEGORIES))
    oos_id_idx, trap_id_idx = np.where(oos_m | id_m)[0], np.where(trap_m | id_m)[0]
    y_oos_val = np.concatenate([np.ones(int(oos_m.sum())), np.zeros(len(val_labels))])
    signal_auroc = {
        k: {
            "eval_oos_vs_id": _binary_metrics(sp["eval"][oos_id_idx], oos_m[oos_id_idx]),
            "eval_trap_vs_id": _binary_metrics(sp["eval"][trap_id_idx], trap_m[trap_id_idx]),
            "eval_oos_vs_val": _binary_metrics(
                np.concatenate([sp["eval"][oos_m], sp["val"]]), y_oos_val
            ),
        }
        for k, sp in all_oos.items()
    }

    thr_by_q = {
        f"q{int(q * 100):02d}": {
            k: float(np.quantile(rel_signals[k]["val"], q)) for k in rel_signals
        }
        for q in (0.01, 0.02, 0.05)
    }
    thr_q02 = thr_by_q["q02"]

    def _run(name: str, vf: np.ndarray | None, ef: np.ndarray | None) -> dict[str, Any]:
        return _eval_guarded_policy(
            name=name,
            val_base_actions=val_base,
            eval_base_actions=eval_base,
            val_extra_flag=vf,
            eval_extra_flag=ef,
            val_preds=preds["val"],
            val_labels=val_labels,
            val_teams_pred=val_teams_pred,
            val_teams_true=val_teams_true,
            val_risks=val_risks,
            eval_cats=eval_cats,
        )

    policy_table = [_run("BASE (POLICY-BALANCED-980)", None, None)]
    for k in rel_signals:
        t = thr_q02[k]
        policy_table.append(
            _run(f"BASE + {k} (val q02)", rel_signals[k]["val"] < t, rel_signals[k]["eval"] < t)
        )

    quantile_sensitivity = []
    for ql, tmap in thr_by_q.items():
        for k in TOP_COMPARE:
            t = tmap[k]
            row = _run(f"BASE + {k} ({ql})", rel_signals[k]["val"] < t, rel_signals[k]["eval"] < t)
            row["threshold"] = round(t, 4)
            quantile_sensitivity.append(row)

    combo_defs = (
        ("pt_knn_k5_OR_ft_proto_pred (q02)", "pt_knn_k5", "ft_proto_pred"),
        ("pt_knn_k5_OR_tfidf_k5 (q02)", "pt_knn_k5", "tfidf_k5"),
        ("pt_proto_max_OR_ft_proto_pred (q02)", "pt_proto_max", "ft_proto_pred"),
        ("ft_knn_k5_OR_tfidf_k5 (q02)", "ft_knn_k5", "tfidf_k5"),
    )
    for cname, s1, s2 in combo_defs:
        vf = (rel_signals[s1]["val"] < thr_q02[s1]) | (rel_signals[s2]["val"] < thr_q02[s2])
        ef = (rel_signals[s1]["eval"] < thr_q02[s1]) | (rel_signals[s2]["eval"] < thr_q02[s2])
        policy_table.append(_run(f"BASE + {cname}", vf, ef))

    auto_eval_base = eval_base == RoutingAction.AUTO_HANDLE.value
    cat_masks = {
        "BASE (POLICY-BALANCED-980)": auto_eval_base,
        "BASE + ft_knn_k5 (q02)": auto_eval_base
        & ~(rel_signals["ft_knn_k5"]["eval"] < thr_q02["ft_knn_k5"]),
        "BASE + pt_knn_k5 (q02)": auto_eval_base
        & ~(rel_signals["pt_knn_k5"]["eval"] < thr_q02["pt_knn_k5"]),
        "BASE + tfidf_k5 (q02)": auto_eval_base
        & ~(rel_signals["tfidf_k5"]["eval"] < thr_q02["tfidf_k5"]),
        "BASE + pt_knn_k5_OR_ft_proto_pred (q02)": auto_eval_base
        & ~(
            (rel_signals["pt_knn_k5"]["eval"] < thr_q02["pt_knn_k5"])
            | (rel_signals["ft_proto_pred"]["eval"] < thr_q02["ft_proto_pred"])
        ),
    }
    cat_auto_rates = {
        pname: {c: round(float(mask[eval_cats == c].mean()), 4) for c in CATEGORY_ORDER}
        for pname, mask in cat_masks.items()
    }
    dev_reg, eval_fail = _collect_probe_diagnostics(
        dev_rows=dev_rows,
        eval_rows=eval_rows,
        dev_decisions=decisions["dev"],
        eval_decisions=decisions["eval"],
        rel_signals=rel_signals,
        thr_q02=thr_q02,
    )

    results: dict[str, Any] = {
        "phase": "5E",
        "model": "EXP-005",
        "calibration": "CAL-001",
        "base_policy": policy.policy_id,
        "pooling": "attention_masked_mean_last_hidden_state",
        "threshold_fit_scope": "val.jsonl quantiles only (never eval probes)",
        "test_set_accessed": False,
        "dev_probe_summary": {
            "total": len(dev_rows),
            "manual_regression": sum(1 for r in dev_rows if r["source"] == "manual_regression"),
            "category_counts": {c: int(np.sum(dev_cats == c)) for c in CATEGORY_ORDER},
        },
        "eval_probe_summary": {
            "total": len(eval_rows),
            "category_counts": {c: int(np.sum(eval_cats == c)) for c in CATEGORY_ORDER},
        },
        "latency": {**latency_info, "scoring_overhead": overhead_ms},
        **{
            f"thresholds_val_{ql}": {k: round(v, 4) for k, v in m.items()}
            for ql, m in thr_by_q.items()
        },
        "signal_auroc": signal_auroc,
        "policy_table_q02": policy_table,
        "quantile_sensitivity": quantile_sensitivity,
        "category_plot_policies": list(cat_masks.keys()),
        "category_auto_rates": cat_auto_rates,
        "dev_regression_details": dev_reg,
        "eval_failures": eval_fail,
    }
    results_path = out_dir / "phase5e_results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for p in generate_phase5e_plots(results, out_dir):
        print(f"[5E] Plot: {p}", flush=True)
    print(f"[5E] Done. Results: {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
