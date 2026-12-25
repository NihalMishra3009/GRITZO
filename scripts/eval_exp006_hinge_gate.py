"""Step 3 — One-shot promotion gate report for EXP-006-HINGE vs EXP-005 + CAL-001.

Evaluates both frozen checkpoints under unchanged POLICY-BALANCED-980 (with the
active high-risk override max(preset, override)) on:
  1. Sealed data/splits/test.jsonl (3,080 rows) — one-shot comparison only.
  2. Eval-only contrast slice (held-out triggers: apple, google, visa, phone +
     configs/contrast_shortcut_benchmark.jsonl negatives).

Computes paired bootstrap 95% CI (B=5,000, seed=42) for delta contrast
false-auto rate (candidate - baseline) and emits PROMOTE-ELIGIBLE or
QUARANTINED without altering any live checkpoint, policy, or API route.
"""

from __future__ import annotations

import gc
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from routing import RoutingPolicyConfig, load_support_team_map, route_batch  # noqa: E402
from training.data import load_label_map  # noqa: E402

TUNING_SUMMARY_PATH = REPO_ROOT / "outputs" / "ablation_hinge" / "hinge_tuning_summary.json"
TRIPLETS_PATH = REPO_ROOT / "configs" / "exp006_hinge_triplets.jsonl"
BENCHMARK_PATH = REPO_ROOT / "configs" / "contrast_shortcut_benchmark.jsonl"
POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
OUT_JSON = REPO_ROOT / "outputs" / "ablation_hinge" / "hinge_eval_report.json"
OUT_MD = REPO_ROOT / "outputs" / "ablation_hinge" / "hinge_eval_report.md"

BASELINE_TEMP = 1.254235
MAX_LEN = 128


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_logits(ckpt_dir: Path, texts: list[str], batch_size: int = 32) -> np.ndarray:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, local_files_only=True, use_kernels=False
    ).to(device)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)
            chunks.append(model(**enc).logits.detach().float().cpu().numpy())
    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(chunks)


def build_policy(base: RoutingPolicyConfig, temp: float, model_id: str) -> RoutingPolicyConfig:
    return RoutingPolicyConfig(
        temperature=temp,
        oos_energy_threshold=base.oos_energy_threshold,
        auto_min_msp=base.auto_min_msp,
        auto_min_margin=base.auto_min_margin,
        clarify_min_msp=base.clarify_min_msp,
        clarify_min_margin=base.clarify_min_margin,
        top_k=base.top_k,
        high_risk_auto_min_msp=0.97,
        high_risk_auto_min_margin=0.94,
        selected_model=model_id,
        calibration_ref="CAL-001" if model_id == "EXP-005" else "CAL-HINGE",
        policy_id=base.policy_id,
    )


def eval_test_metrics(
    logits: np.ndarray,
    y_true: np.ndarray,
    true_labels: list[str],
    id2label: dict[int, str],
    team_map: Any,
    policy: RoutingPolicyConfig,
) -> dict[str, float]:
    preds = logits.argmax(axis=1)
    decs = route_batch(logits=logits, id2label=id2label, config=policy, team_map=team_map)
    auto_idx = [i for i, d in enumerate(decs) if d.action.value == "auto_handle"]
    auto_ok = sum(1 for i in auto_idx if decs[i].predicted_intent == true_labels[i])
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 6),
        "auto_coverage": round(len(auto_idx) / len(decs), 6),
        "auto_precision": round(auto_ok / max(1, len(auto_idx)), 6),
        "auto_count": len(auto_idx),
    }


def eval_contrast_slice(
    logits: np.ndarray,
    rows: list[dict[str, Any]],
    id2label: dict[int, str],
    team_map: Any,
    policy: RoutingPolicyConfig,
) -> tuple[dict[str, Any], np.ndarray]:
    decs = route_batch(logits=logits, id2label=id2label, config=policy, team_map=team_map)
    is_auto = np.array([1.0 if d.action.value == "auto_handle" else 0.0 for d in decs])
    oos_idx = [i for i, r in enumerate(rows) if r["kind"] == "oos"]
    amb_idx = [i for i, r in enumerate(rows) if r["kind"] == "ambiguous"]
    neg_idx = oos_idx + amb_idx
    return (
        {
            "oos_count": len(oos_idx),
            "oos_false_auto_rate": round(float(is_auto[oos_idx].mean()), 4),
            "ambiguous_count": len(amb_idx),
            "ambiguous_false_auto_rate": round(float(is_auto[amb_idx].mean()), 4),
            "combined_neg_count": len(neg_idx),
            "combined_false_auto_rate": round(float(is_auto[neg_idx].mean()), 4),
        },
        is_auto[neg_idx],
    )


def paired_bootstrap_ci(
    base_vec: np.ndarray, cand_vec: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    diff = cand_vec - base_vec
    mean_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    samples = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return round(mean_diff, 4), round(float(lo), 4), round(float(hi), 4)


def check_live_runtime() -> dict[str, Any]:
    health = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/api/v1/health").read())
    openapi = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/openapi.json").read())
    routes = len(openapi["paths"])
    return {
        "store_raw_text": health["store_raw_text"],
        "openapi_route_count": routes,
        "live_model_id": health["model_id"],
        "live_policy_id": health["active_policy_id"],
    }


def main() -> int:
    load_workspace_env()
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / "splits"
    base_ckpt = paths["INTENTFIT_CHECKPOINTS_DIR"] / "exp005_e8_lr5e5" / "best"
    cand_ckpt = REPO_ROOT / "checkpoints" / "exp006_hinge" / "best"
    tuning = json.loads(TUNING_SUMMARY_PATH.read_text(encoding="utf-8"))
    cand_temp = float(tuning["selected_candidate"]["temperature"])

    id2label, _ = load_label_map(splits_dir / "label_map.json")
    team_map = load_support_team_map(
        REPO_ROOT / "configs" / "support_team_map.json",
        expected_intents=set(id2label.values()),
    )
    base_cfg = RoutingPolicyConfig.load(POLICY_PATH)
    pol_base = build_policy(base_cfg, BASELINE_TEMP, "EXP-005")
    pol_cand = build_policy(base_cfg, cand_temp, "EXP-006-HINGE")

    # 1. One-shot sealed test.jsonl evaluation
    test_rows = load_jsonl(splits_dir / "test.jsonl")
    test_texts = [str(r["text"]) for r in test_rows]
    y_true = np.array([int(r["label"]) for r in test_rows], dtype=np.int64)
    true_labels = [id2label[int(y)] for y in y_true]

    base_test_logits = run_logits(base_ckpt, test_texts)
    cand_test_logits = run_logits(cand_ckpt, test_texts)
    base_test = eval_test_metrics(
        base_test_logits, y_true, true_labels, id2label, team_map, pol_base
    )
    cand_test = eval_test_metrics(
        cand_test_logits, y_true, true_labels, id2label, team_map, pol_cand
    )

    # 2. Eval-only contrast slice (eval_only triplets + shortcut benchmark negatives)
    contrast_rows: list[dict[str, Any]] = []
    for r in load_jsonl(TRIPLETS_PATH):
        if r["split"] == "eval_only" and r["label"] in {"oos", "ambiguous"}:
            contrast_rows.append({"text": str(r["text"]), "kind": str(r["label"])})
    for r in load_jsonl(BENCHMARK_PATH):
        if r["category"] == "homonym_oos_trap":
            contrast_rows.append({"text": str(r["text"]), "kind": "oos"})
        elif r["category"] == "ambiguous_stub":
            contrast_rows.append({"text": str(r["text"]), "kind": "ambiguous"})

    c_texts = [r["text"] for r in contrast_rows]
    base_c_logits = run_logits(base_ckpt, c_texts)
    cand_c_logits = run_logits(cand_ckpt, c_texts)
    base_c, base_vec = eval_contrast_slice(
        base_c_logits, contrast_rows, id2label, team_map, pol_base
    )
    cand_c, cand_vec = eval_contrast_slice(
        cand_c_logits, contrast_rows, id2label, team_map, pol_cand
    )
    delta_mean, ci_lo, ci_hi = paired_bootstrap_ci(base_vec, cand_vec)

    # 3. Live runtime guardrails
    runtime = check_live_runtime()

    checks = {
        "test_accuracy_ge_baseline": cand_test["accuracy"] >= base_test["accuracy"],
        "test_macro_f1_ge_baseline": cand_test["macro_f1"] >= base_test["macro_f1"],
        "test_auto_precision_ge_baseline": (
            cand_test["auto_precision"] >= base_test["auto_precision"]
        ),
        "test_auto_coverage_ge_baseline": cand_test["auto_coverage"] >= base_test["auto_coverage"],
        "contrast_ci_strictly_below_zero": ci_hi < 0.0,
        "oos_false_auto_not_worse": cand_c["oos_false_auto_rate"] <= base_c["oos_false_auto_rate"],
        "ambiguous_false_auto_not_worse": (
            cand_c["ambiguous_false_auto_rate"] <= base_c["ambiguous_false_auto_rate"]
        ),
        "store_raw_text_false": runtime["store_raw_text"] is False,
        "openapi_13_routes": runtime["openapi_route_count"] == 13,
    }
    verdict = "PROMOTE-ELIGIBLE" if all(checks.values()) else "QUARANTINED"

    report = {
        "verdict": verdict,
        "candidate_params": tuning["selected_candidate"],
        "baseline_temperature": BASELINE_TEMP,
        "candidate_temperature": cand_temp,
        "policy": base_cfg.policy_id,
        "test_jsonl": {"rows": len(test_rows), "baseline": base_test, "candidate": cand_test},
        "contrast_eval_only": {
            "baseline": base_c,
            "candidate": cand_c,
            "delta_combined_false_auto_rate": delta_mean,
            "paired_bootstrap_95_ci": [ci_lo, ci_hi],
            "bootstrap_samples": 5000,
        },
        "live_runtime_check": runtime,
        "gate_checks": checks,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def pf(key: str) -> str:
        return "PASS" if checks[key] else "FAIL"

    md = "\n".join([
        "# EXP-006-HINGE — One-Shot Promotion Gate Report",
        "",
        f"**Verdict:** **`{verdict}`** *(live model NOT swapped)*",
        "",
        f"- **Policy:** `{base_cfg.policy_id}` (`high_risk_protection_enabled=true`)",
        f"- **Selected Hyperparameters:** `lambda={tuning['selected_candidate']['lambda_hinge']}`, "
        f"`margin={tuning['selected_candidate']['margin']}`, `T_hinge={cand_temp:.6f}` "
        f"(vs `CAL-001 T={BASELINE_TEMP}`)",
        "",
        "## 1. Sealed `test.jsonl` (3,080 rows)",
        "",
        "| Metric | EXP-005 + CAL-001 | EXP-006-HINGE | Gate (`>=`) |",
        "|---|---|---|---|",
        f"| Accuracy | {base_test['accuracy']:.6f} | {cand_test['accuracy']:.6f} "
        f"| {pf('test_accuracy_ge_baseline')} |",
        f"| Macro-F1 | {base_test['macro_f1']:.6f} | {cand_test['macro_f1']:.6f} "
        f"| {pf('test_macro_f1_ge_baseline')} |",
        f"| Auto-Route Precision | {base_test['auto_precision']:.6f} "
        f"| {cand_test['auto_precision']:.6f} | {pf('test_auto_precision_ge_baseline')} |",
        f"| Auto-Route Coverage | {base_test['auto_coverage']:.6f} "
        f"| {cand_test['auto_coverage']:.6f} | {pf('test_auto_coverage_ge_baseline')} |",
        "",
        "## 2. Eval-Only Contrast Slice (Held-Out Triggers + Shortcut Traps/Stubs)",
        "",
        "| Metric | EXP-005 + CAL-001 | EXP-006-HINGE | Gate |",
        "|---|---|---|---|",
        f"| OOS False-Auto Rate (n={base_c['oos_count']}) | {base_c['oos_false_auto_rate']:.4f} "
        f"| {cand_c['oos_false_auto_rate']:.4f} | {pf('oos_false_auto_not_worse')} |",
        f"| Ambiguous False-Auto Rate (n={base_c['ambiguous_count']}) "
        f"| {base_c['ambiguous_false_auto_rate']:.4f} | {cand_c['ambiguous_false_auto_rate']:.4f} "
        f"| {pf('ambiguous_false_auto_not_worse')} |",
        f"| Combined False-Auto Rate (n={base_c['combined_neg_count']}) "
        f"| {base_c['combined_false_auto_rate']:.4f} | {cand_c['combined_false_auto_rate']:.4f} "
        f"| delta={delta_mean:+.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}] "
        f"({pf('contrast_ci_strictly_below_zero')}) |",
        "",
        "## 3. Runtime Guardrails",
        "",
        f"- `store_raw_text`: `{runtime['store_raw_text']}` ({pf('store_raw_text_false')})",
        f"- OpenAPI `/api/v1` routes: `{runtime['openapi_route_count']}` "
        f"({pf('openapi_13_routes')})",
        f"- Live model still active: `{runtime['live_model_id']}` / `{runtime['live_policy_id']}`",
        "",
    ])
    OUT_MD.write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
