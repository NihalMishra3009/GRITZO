"""Isolated contrast & lexical-shortcut ablation harness.

Evaluates frozen EXP-005 + CAL-001 (T = 1.254235) on
configs/contrast_shortcut_benchmark.jsonl and compares POLICY-BALANCED-980
against the shadow policy configs/policy_contrast_guard.json without touching
production inference, routing, or data/splits/test.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.env_config import get_storage_paths, load_workspace_env  # noqa: E402
from scripts.routing import (  # noqa: E402
    RoutingAction,
    RoutingPolicyConfig,
    load_support_team_map,
    route_batch,
)
from scripts.training.data import load_label_map  # noqa: E402

BENCHMARK_PATH = REPO_ROOT / "configs" / "contrast_shortcut_benchmark.jsonl"
BALANCED_POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
SHADOW_POLICY_PATH = REPO_ROOT / "configs" / "policy_contrast_guard.json"
OUT_PATH = REPO_ROOT / "outputs" / "ablation_contrast" / "contrast_ablation_report.json"


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_frozen_logits(checkpoint_dir: Path, texts: list[str]) -> np.ndarray:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)
    model.eval()
    with torch.inference_mode():
        enc = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.detach().cpu().numpy()
    return logits


def apply_shadow_guard(
    text: str,
    base_decision: Any,
    shadow_cfg: dict[str, Any],
) -> str:
    """Shadow-only short/ambiguous-context abstention + energy/margin check."""
    action = base_decision.action.value
    if action != RoutingAction.AUTO_HANDLE.value:
        return action

    word_count = len([w for w in text.strip().split() if w])
    if word_count <= int(shadow_cfg["short_stub_max_words"]):
        if base_decision.energy >= float(shadow_cfg["short_context_energy_threshold"]):
            return RoutingAction.SUSPECTED_OOS_REVIEW.value
        return RoutingAction.CLARIFY_WITH_TOP_K.value

    if word_count <= int(shadow_cfg["short_context_max_words"]):
        if base_decision.energy >= float(shadow_cfg["short_context_energy_threshold"]):
            return RoutingAction.SUSPECTED_OOS_REVIEW.value
        if (
            base_decision.calibrated_confidence < float(shadow_cfg["short_context_auto_min_msp"])
            or base_decision.top1_top2_margin < float(shadow_cfg["short_context_auto_min_margin"])
        ):
            return RoutingAction.CLARIFY_WITH_TOP_K.value

    return action


def summarize_policy(
    rows: list[dict[str, Any]],
    actions: list[str],
    decisions: list[Any],
) -> dict[str, Any]:
    in_scope_idx = [i for i, r in enumerate(rows) if r["category"] == "in_scope_banking"]
    trap_idx = [i for i, r in enumerate(rows) if r["category"] == "homonym_oos_trap"]
    stub_idx = [i for i, r in enumerate(rows) if r["category"] == "ambiguous_stub"]
    abstain_idx = trap_idx + stub_idx

    in_auto = [i for i in in_scope_idx if actions[i] == RoutingAction.AUTO_HANDLE.value]
    in_auto_ok = [
        i for i in in_auto if decisions[i].predicted_intent == rows[i]["expected_intent"]
    ]
    trap_false_auto = [i for i in trap_idx if actions[i] == RoutingAction.AUTO_HANDLE.value]
    stub_false_auto = [i for i in stub_idx if actions[i] == RoutingAction.AUTO_HANDLE.value]
    total_false_auto = trap_false_auto + stub_false_auto

    return {
        "in_scope_count": len(in_scope_idx),
        "in_scope_auto_coverage": round(len(in_auto) / len(in_scope_idx), 4),
        "in_scope_auto_accuracy": round(len(in_auto_ok) / len(in_auto), 4) if in_auto else 0.0,
        "homonym_trap_count": len(trap_idx),
        "homonym_oos_catch_rate": round(1.0 - (len(trap_false_auto) / len(trap_idx)), 4),
        "ambiguous_stub_count": len(stub_idx),
        "stub_abstention_rate": round(1.0 - (len(stub_false_auto) / len(stub_idx)), 4),
        "false_auto_rate": round(len(total_false_auto) / len(abstain_idx), 4),
        "false_auto_examples": [
            {
                "probe_id": rows[i]["probe_id"],
                "text": rows[i]["text"],
                "pred_intent": decisions[i].predicted_intent,
                "conf": round(float(decisions[i].calibrated_confidence), 4),
                "margin": round(float(decisions[i].top1_top2_margin), 4),
                "energy": round(float(decisions[i].energy), 4),
            }
            for i in total_false_auto
        ],
    }


def main() -> None:
    load_workspace_env()
    paths = get_storage_paths()
    rows = load_benchmark(BENCHMARK_PATH)
    texts = [r["text"] for r in rows]

    id2label, _ = load_label_map(paths["INTENTFIT_DATA_DIR"] / "splits" / "label_map.json")
    team_map = load_support_team_map(
        REPO_ROOT / "configs" / "support_team_map.json",
        expected_intents=set(id2label.values()),
    )
    ckpt_dir = paths["INTENTFIT_CHECKPOINTS_DIR"] / "exp005_e8_lr5e5" / "best"
    logits = run_frozen_logits(ckpt_dir, texts)

    base_policy = RoutingPolicyConfig.load(BALANCED_POLICY_PATH)
    base_decisions = route_batch(
        logits=logits, id2label=id2label, config=base_policy, team_map=team_map
    )
    base_actions = [d.action.value for d in base_decisions]

    shadow_cfg = json.loads(SHADOW_POLICY_PATH.read_text(encoding="utf-8"))
    shadow_actions = [
        apply_shadow_guard(rows[i]["text"], base_decisions[i], shadow_cfg)
        for i in range(len(rows))
    ]

    report = {
        "benchmark": "configs/contrast_shortcut_benchmark.jsonl",
        "total_rows": len(rows),
        "model": "EXP-005 + CAL-001 (T=1.254235)",
        "policy_balanced_980": summarize_policy(rows, base_actions, base_decisions),
        "policy_contrast_guard_shadow": summarize_policy(rows, shadow_actions, base_decisions),
        "per_row": [
            {
                "probe_id": rows[i]["probe_id"],
                "category": rows[i]["category"],
                "text": rows[i]["text"],
                "pred_intent": base_decisions[i].predicted_intent,
                "conf": round(float(base_decisions[i].calibrated_confidence), 4),
                "margin": round(float(base_decisions[i].top1_top2_margin), 4),
                "energy": round(float(base_decisions[i].energy), 4),
                "balanced_action": base_actions[i],
                "shadow_action": shadow_actions[i],
            }
            for i in range(len(rows))
        ],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "policy_balanced_980": report["policy_balanced_980"],
        "policy_contrast_guard_shadow": report["policy_contrast_guard_shadow"],
    }, indent=2))


if __name__ == "__main__":
    main()
