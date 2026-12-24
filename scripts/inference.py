"""Integrated offline inference interface for IntentFit (Phase 5D).

Loads the preserved ``EXP-005`` checkpoint strictly offline, applies
``CAL-001`` temperature scaling, enriches predictions with the 77-intent
support-team and operational risk-tier map, and applies a versioned routing
policy JSON (default: ``configs/policy_balanced_980.json``).

No external APIs, LLMs, or internet access are required at runtime.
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
from routing import RoutingDecision, RoutingPolicyConfig, load_support_team_map, route_batch  # noqa: E402
from training.data import load_label_map  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
DEFAULT_TEAM_MAP_PATH = REPO_ROOT / "configs" / "support_team_map.json"
DEFAULT_EXP_NAME = "exp005_e8_lr5e5"


class IntentFitPredictor:
    """Offline end-to-end predictor accepting raw customer support text."""

    def __init__(
        self,
        *,
        checkpoint_dir: Path | None = None,
        policy_path: Path = DEFAULT_POLICY_PATH,
        team_map_path: Path = DEFAULT_TEAM_MAP_PATH,
        label_map_path: Path | None = None,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        load_workspace_env()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        paths = get_storage_paths()

        self.checkpoint_dir = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else paths["INTENTFIT_CHECKPOINTS_DIR"] / DEFAULT_EXP_NAME / "best"
        )
        self.label_map_path = (
            Path(label_map_path)
            if label_map_path is not None
            else paths["INTENTFIT_DATA_DIR"] / "splits" / "label_map.json"
        )
        self.policy_path = Path(policy_path)
        self.team_map_path = Path(team_map_path)
        self.max_length = int(max_length)

        if not self.checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")

        self.id2label, _ = load_label_map(self.label_map_path)
        self.team_map = load_support_team_map(
            self.team_map_path, expected_intents=set(self.id2label.values())
        )
        self.policy = RoutingPolicyConfig.load(self.policy_path)

        target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self.device = torch.device(target_device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint_dir,
            local_files_only=True,
            use_kernels=False,
        )
        self.model.to(self.device)
        self.model.eval()

    def _forward_logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        return logits.float().cpu().numpy()

    def _format_decision(self, text: str, dec: RoutingDecision) -> dict[str, Any]:
        payload = dec.to_dict()
        payload["input_text"] = text
        payload["policy_id"] = self.policy.policy_id
        payload["model_id"] = self.policy.selected_model
        payload["temperature"] = self.policy.temperature
        return payload

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run offline batched inference and return structured routing results."""
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Query at index {idx} must be a non-empty string.")
        logits = self._forward_logits(texts)
        decisions = route_batch(logits, self.id2label, self.policy, team_map=self.team_map)
        return [self._format_decision(t, d) for t, d in zip(texts, decisions, strict=True)]

    def predict(self, text: str) -> dict[str, Any]:
        """Run offline inference on a single raw customer query."""
        return self.predict_batch([text])[0]


def benchmark_inference(
    predictor: IntentFitPredictor,
    sample_texts: list[str],
    *,
    single_runs: int = 30,
) -> dict[str, Any]:
    """Measure single-query latency, batch latency, and single-vs-batch consistency."""
    # Warmup GPU/CPU kernels.
    _ = predictor.predict_batch(sample_texts[:4])
    if predictor.device.type == "cuda":
        predictor._torch.cuda.synchronize()

    # Single-query latency across sample texts.
    single_times_ms: list[float] = []
    single_outputs: list[dict[str, Any]] = []
    for i in range(single_runs):
        text = sample_texts[i % len(sample_texts)]
        t0 = time.perf_counter()
        out = predictor.predict(text)
        if predictor.device.type == "cuda":
            predictor._torch.cuda.synchronize()
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if i < len(sample_texts):
            single_outputs.append(out)

    # Batch latency across full list.
    t0 = time.perf_counter()
    batch_outputs = predictor.predict_batch(sample_texts)
    if predictor.device.type == "cuda":
        predictor._torch.cuda.synchronize()
    batch_total_ms = (time.perf_counter() - t0) * 1000.0

    # Consistency check: single vs batched predictions.
    max_conf_diff = max(
        abs(s["calibrated_confidence"] - b["calibrated_confidence"])
        for s, b in zip(single_outputs, batch_outputs, strict=True)
    )
    intent_matches = sum(
        1
        for s, b in zip(single_outputs, batch_outputs, strict=True)
        if s["predicted_intent"] == b["predicted_intent"]
    )
    action_matches = sum(
        1 for s, b in zip(single_outputs, batch_outputs, strict=True) if s["action"] == b["action"]
    )

    arr = np.array(single_times_ms)
    return {
        "device": str(predictor.device),
        "policy_id": predictor.policy.policy_id,
        "batch_size": len(sample_texts),
        "single_runs": single_runs,
        "single_latency_ms": {
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        },
        "batch_total_ms": round(batch_total_ms, 2),
        "batch_per_query_ms": round(batch_total_ms / len(sample_texts), 2),
        "consistency": {
            "queries_compared": len(sample_texts),
            "intent_matches": intent_matches,
            "action_matches": action_matches,
            "max_abs_confidence_diff": round(float(max_conf_diff), 6),
        },
    }


def main() -> int:
    sample_queries = [
        "My new debit card arrived today, how do I activate it?",
        "I noticed a card payment I do not recognize on my statement.",
        "atm ate my crd pls help me get it bck",
        "There is a problem with my payment.",
        "Can you recommend a good Italian restaurant near the airport?",
        "What is the current USD to EUR exchange rate?",
        "I forgot my app passcode and cannot sign in.",
        "How long does a bank transfer usually take to arrive?",
        "Do you offer fixed-rate 30-year home mortgages?",
        "I want to close my account permanently.",
        "I was charged twice for the same coffee purchase yesterday.",
        "Where do I link my existing card inside the app?",
        "Please help me verify my identity for my account.",
        "My contactless payment stopped working at the supermarket.",
        "I tried to top up my account by card and it failed.",
        "What is the fee for withdrawing cash abroad?",
    ]
    predictor = IntentFitPredictor()
    bench = benchmark_inference(predictor, sample_queries, single_runs=32)
    demo_outputs = predictor.predict_batch(sample_queries[:5])

    load_workspace_env()
    out_dir = get_storage_paths()["INTENTFIT_OUTPUTS_DIR"] / "phase5d"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inference_benchmark.json").write_text(
        json.dumps({"benchmark": bench, "sample_outputs": demo_outputs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Inference benchmark complete | device={bench['device']} | policy={bench['policy_id']}")
    print(
        f"  single: mean={bench['single_latency_ms']['mean']}ms | "
        f"p50={bench['single_latency_ms']['p50']}ms | p95={bench['single_latency_ms']['p95']}ms"
    )
    print(
        f"  batch({bench['batch_size']}): total={bench['batch_total_ms']}ms "
        f"({bench['batch_per_query_ms']}ms/query)"
    )
    print(
        f"  consistency: intent={bench['consistency']['intent_matches']}/{bench['batch_size']} | "
        f"action={bench['consistency']['action_matches']}/{bench['batch_size']} | "
        f"max_conf_diff={bench['consistency']['max_abs_confidence_diff']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
