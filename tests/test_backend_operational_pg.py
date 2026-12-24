"""Unit and isolated PostgreSQL integration tests for Phase 6B.3 operational APIs."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from routing import RoutingPolicyConfig  # noqa: E402

from backend.database import build_engine  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.services.batch_service import parse_batch_upload  # noqa: E402
from backend.settings import load_settings  # noqa: E402


class _StubPredictor:
    def __init__(self) -> None:
        self.device = "cpu"
        self.policy = RoutingPolicyConfig.load(ROOT_DIR / "configs" / "policy_balanced_980.json")
        self.batch_calls = 0

    def predict(self, text: str) -> dict[str, Any]:
        lowered = text.lower()
        if "restaurant" in lowered:
            return self._make(
                text,
                "supported_cards_and_currencies",
                "fx_currency",
                "low",
                "suspected_oos_review",
                0.35,
                0.15,
                -2.6,
            )
        if "fraud" in lowered or "stolen" in lowered:
            return self._make(
                text,
                "lost_or_stolen_card",
                "fraud_disputes_security",
                "high",
                "human_escalate",
                0.48,
                0.10,
                -5.4,
            )
        if "unclear" in lowered:
            return self._make(
                text,
                "declined_card_payment",
                "card_payments_atm",
                "medium",
                "clarify_with_top_k",
                0.68,
                0.38,
                -5.8,
            )
        return self._make(
            text,
            "activate_my_card",
            "cards_fulfillment",
            "low",
            "auto_handle",
            0.96,
            0.94,
            -8.2,
        )

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        self.batch_calls += 1
        return [self.predict(t) for t in texts]

    def _make(
        self,
        text: str,
        intent: str,
        team: str,
        risk: str,
        action: str,
        conf: float,
        margin: float,
        energy: float,
    ) -> dict[str, Any]:
        return {
            "input_text": text,
            "action": action,
            "reason_code": f"stub_{action}",
            "predicted_intent": intent,
            "support_team": team,
            "risk_tier": risk,
            "calibrated_confidence": conf,
            "top1_top2_margin": margin,
            "normalized_entropy": 0.12 if action == "auto_handle" else 0.52,
            "energy": energy,
            "top_k_candidates": [
                {
                    "intent": intent,
                    "probability": conf,
                    "support_team": team,
                    "risk_tier": risk,
                }
            ],
            "requires_human_review": action != "auto_handle",
            "explanation": f"Stub decision: {action}",
            "limitation_note": "Single-label limitation.",
            "policy_id": self.policy.policy_id,
            "model_id": self.policy.selected_model,
            "temperature": self.policy.temperature,
        }


def _safe_test_pg_url() -> str | None:
    url = os.environ.get("TEST_DATABASE_URL") or load_settings().test_database_url
    if not url:
        return None
    db_name = urlparse(url.replace("postgresql+psycopg://", "postgresql://")).path.lstrip("/")
    if not db_name.endswith("_test"):
        raise RuntimeError(f"Refusing tests against non-test DB '{db_name}'.")
    return url


def test_parse_batch_upload_validation_and_partial_errors() -> None:
    # CSV with properly quoted comma-containing message + blank row + oversized row.
    csv_bytes = (
        f'text\n"My new debit card arrived today, how do I activate it?"\n   \n{"a" * 2005}\n'
    ).encode()
    fmt, rows = parse_batch_upload(csv_bytes, filename="sample.csv")
    assert fmt == "csv"
    assert len(rows) == 3
    assert rows[0].text == "My new debit card arrived today, how do I activate it?"
    assert rows[1].error == "Message is empty."
    assert "exceeds" in (rows[2].error or "")

    # JSON array of mixed strings/objects/bad types.
    js_bytes = json.dumps(["hello card", {"text": "check fee"}, {"wrong": 1}, 42]).encode("utf-8")
    fmt, rows = parse_batch_upload(js_bytes, filename="sample.json")
    assert fmt == "json"
    assert sum(1 for r in rows if r.text is not None) == 2
    assert sum(1 for r in rows if r.error is not None) == 2

    # Unsupported extension, missing column, size limit, row limit.
    with pytest.raises(ValueError, match="unsupported_type"):
        parse_batch_upload(b"abc", filename="bad.xml")
    with pytest.raises(ValueError, match="missing_column"):
        parse_batch_upload(b"msg\nhello\n", filename="bad.csv", text_column="text")
    with pytest.raises(ValueError, match="size_limit"):
        parse_batch_upload(b"x" * 20, filename="big.csv", max_bytes=10)
    big_json = json.dumps(["msg"] * 1001).encode("utf-8")
    with pytest.raises(ValueError, match="row_limit"):
        parse_batch_upload(big_json, filename="rows.json", max_rows=1000)


def test_operational_apis_end_to_end_on_isolated_pg() -> None:
    pg_url = _safe_test_pg_url()
    if pg_url is None:
        pytest.skip("TEST_DATABASE_URL not configured.")

    alembic_cfg = Config(str(ROOT_DIR / "alembic.ini"))
    alembic_cfg.attributes["db_url"] = pg_url
    command.upgrade(alembic_cfg, "head")

    engine = build_engine(pg_url)
    try:
        with engine.connect() as conn:
            current_db = str(conn.exec_driver_sql("SELECT current_database()").scalar_one())
        if not current_db.endswith("_test"):
            raise RuntimeError(f"Refusing destructive op on non-test DB '{current_db}'.")
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "TRUNCATE TABLE ticket_reviews, tickets, batches, routing_config_history"
            )
        base = load_settings()
        cfg = type(base)(
            **{
                **base.__dict__,
                "database_url": pg_url,
                "autoload_model": False,
                "store_raw_text": False,
            }
        )
        pred = _StubPredictor()
        app = create_app(settings=cfg, predictor=pred, db_engine=engine)
        with TestClient(app) as client:
            # 1. Empty state Overview — strictly zeros / nulls (no fake data).
            r_empty = client.get("/api/v1/overview")
            assert r_empty.status_code == 200
            ov0 = r_empty.json()
            assert ov0["total_tickets"] == 0
            assert ov0["auto_routing_rate"] is None
            assert ov0["human_feedback"]["verified_operational_accuracy"] is None
            assert ov0["latency_ms"]["sample_count"] == 0

            # 2. Seed live triage across all 4 routing outcomes.
            t_auto = client.post("/api/v1/triage", json={"text": "activate my card"}).json()
            t_clar = client.post("/api/v1/triage", json={"text": "unclear payment issue"}).json()
            t_esc = client.post("/api/v1/triage", json={"text": "stolen card fraud"}).json()
            t_oos = client.post(
                "/api/v1/triage", json={"text": "Italian restaurant recommendation"}
            ).json()
            assert t_oos["action"] == "suspected_oos_review"

            # 3. Review queue filtering, sorting, pagination & lifecycle transitions.
            q_all = client.get("/api/v1/queue?sort_by=risk_tier&sort_order=desc").json()
            assert q_all["total"] == 3  # pending only (excludes auto_handled)
            assert q_all["items"][0]["risk_tier"] == "high"

            q_oos = client.get("/api/v1/queue?action=suspected_oos_review").json()
            assert q_oos["total"] == 1

            # Request clarification -> reassign -> invalid correct -> valid correct -> resolve.
            r_clar = client.patch(
                f"/api/v1/queue/{t_esc['ticket_id']}/review",
                json={"decision": "request_clarification", "reviewer_note": "Ask date."},
            )
            assert r_clar.status_code == 200
            assert r_clar.json()["ticket"]["status"] == "pending_clarification"

            r_bad_intent = client.patch(
                f"/api/v1/queue/{t_esc['ticket_id']}/review",
                json={"decision": "correct", "new_intent": "not_a_real_intent"},
            )
            assert r_bad_intent.status_code == 422

            r_corr = client.patch(
                f"/api/v1/queue/{t_esc['ticket_id']}/review",
                json={"decision": "correct", "new_intent": "card_arrival"},
            )
            assert r_corr.status_code == 200
            assert r_corr.json()["ticket"]["final_team"] == "cards_fulfillment"

            r_conf = client.patch(
                f"/api/v1/queue/{t_clar['ticket_id']}/review",
                json={"decision": "confirm", "reviewer_note": "Looks right."},
            )
            assert r_conf.status_code == 200

            r_res = client.patch(
                f"/api/v1/queue/{t_esc['ticket_id']}/review",
                json={"decision": "resolve"},
            )
            assert r_res.status_code == 200
            # Terminal status cannot reopen -> 409 Conflict.
            r_conflict = client.patch(
                f"/api/v1/queue/{t_esc['ticket_id']}/review",
                json={"decision": "confirm"},
            )
            assert r_conflict.status_code == 409

            detail = client.get(f"/api/v1/queue/{t_esc['ticket_id']}").json()
            assert len(detail["reviews"]) == 3

            # 4. Batch CSV upload with 1 partial failure + safe export.
            csv_data = b"text\n=SUM(1,2) activate card\n   \nstolen card help\n"
            r_batch = client.post(
                "/api/v1/batches",
                files={"file": ("mixed.csv", io.BytesIO(csv_data), "text/csv")},
            )
            assert r_batch.status_code == 200
            batch_id = r_batch.json()["batch_id"]
            assert r_batch.json()["total_rows"] == 3
            assert r_batch.json()["processed_rows"] == 2
            assert r_batch.json()["failed_rows"] == 1
            assert pred.batch_calls == 1

            r_bdetail = client.get(f"/api/v1/batches/{batch_id}?risk_tier=high").json()
            assert r_bdetail["total"] == 1

            r_csv_exp = client.get(f"/api/v1/batches/{batch_id}/export?format=csv")
            assert r_csv_exp.status_code == 200
            assert "text/csv" in r_csv_exp.headers["content-type"]
            assert "activate card" not in r_csv_exp.text  # raw text NOT stored/exported!
            assert r_csv_exp.headers["content-disposition"].endswith(f'{batch_id}.csv"')

            # 5. Overview matches exact DB rows: 4 live + 2 batch = 6 tickets.
            ov = client.get("/api/v1/overview").json()
            assert ov["total_tickets"] == 6
            assert ov["auto_handled_count"] == 2  # t_auto + batch row 1
            assert ov["resolved_count"] == 1
            assert ov["human_feedback"]["evaluated_count"] == 2
            assert ov["human_feedback"]["confirmed_count"] == 1
            assert ov["human_feedback"]["corrected_count"] == 1
            assert ov["human_feedback"]["verified_operational_accuracy"] == pytest.approx(0.5)
            assert ov["human_feedback"]["human_correction_rate"] == pytest.approx(0.5)
            assert ov["latency_ms"]["sample_count"] == 6

            # 6. Routing config switch without weight reload + persistence across restart.
            pred_id_before = id(app.state.inference._predictor)
            r_put = client.put(
                "/api/v1/config/routing",
                json={"mode": "strict", "high_risk_protection_enabled": True},
            )
            assert r_put.status_code == 200
            assert id(app.state.inference._predictor) == pred_id_before
            eff = r_put.json()["effective_policy"]
            assert eff["high_risk_auto_min_msp"] == pytest.approx(0.970)
            assert eff["high_risk_auto_min_margin"] == pytest.approx(0.975)  # max(0.975, 0.940)

            # Concurrent triage requests remain safe under singleton lock.
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        client.post,
                        "/api/v1/triage",
                        json={"text": f"activate my card #{i}"},
                    )
                    for i in range(6)
                ]
                for fut in futs:
                    resp = fut.result()
                    assert resp.status_code == 200
                    assert resp.json()["policy_id"] == "POLICY-STRICT-990"

            assert t_auto["policy_id"] == "POLICY-BALANCED-980"

        # Simulate backend restart: fresh app restores strict + high_risk from PG.
        pred2 = _StubPredictor()
        app2 = create_app(settings=cfg, predictor=pred2, db_engine=engine)
        with TestClient(app2) as client2:
            r_cfg2 = client2.get("/api/v1/config/routing")
            assert r_cfg2.status_code == 200
            assert r_cfg2.json()["active_mode"] == "strict"
            assert r_cfg2.json()["high_risk_protection_enabled"] is True
            assert len(r_cfg2.json()["history"]) == 1
    finally:
        engine.dispose()
