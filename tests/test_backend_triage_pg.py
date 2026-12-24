"""Unit and isolated PostgreSQL integration tests for Phase 6B.2."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from routing import RoutingPolicyConfig  # noqa: E402

from backend.database import DatabaseManager, build_engine  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.models import Batch, RoutingConfigHistory, Ticket, TicketReview  # noqa: E402
from backend.privacy import (  # noqa: E402
    extract_text_metadata,
    neutralize_csv_cell,
    prepare_stored_text,
    redact_for_demo,
)
from backend.repository import (  # noqa: E402
    create_ticket_from_inference,
    initial_status_for_action,
    record_config_change,
    transition_ticket_status,
    validate_status_transition,
)
from backend.services.inference_service import InferenceService  # noqa: E402
from backend.settings import load_settings  # noqa: E402


class _FakePredictor:
    def __init__(self, *, fail: bool = False, action: str = "auto_handle") -> None:
        self.device = "cpu"
        self.fail = fail
        self.action = action
        self.policy = RoutingPolicyConfig.load(ROOT_DIR / "configs" / "policy_balanced_980.json")

    def predict(self, text: str) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("Simulated inference failure")
        return {
            "input_text": text,
            "action": self.action,
            "reason_code": "high_confidence_clear_margin",
            "predicted_intent": "activate_my_card",
            "support_team": "cards_fulfillment",
            "risk_tier": "low",
            "calibrated_confidence": 0.94,
            "top1_top2_margin": 0.90,
            "normalized_entropy": 0.08,
            "energy": -7.8,
            "top_k_candidates": [
                {
                    "intent": "activate_my_card",
                    "probability": 0.94,
                    "support_team": "cards_fulfillment",
                    "risk_tier": "low",
                }
            ],
            "requires_human_review": self.action != "auto_handle",
            "explanation": "Stub explanation.",
            "limitation_note": "Single-label limitation.",
            "policy_id": self.policy.policy_id,
            "model_id": self.policy.selected_model,
            "temperature": self.policy.temperature,
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.predict(t) for t in texts]


def _get_safe_test_pg_url() -> str | None:
    """Return TEST_DATABASE_URL only if it points to an isolated ``*_test`` DB."""
    url = os.environ.get("TEST_DATABASE_URL") or load_settings().test_database_url
    if not url:
        return None
    db_name = urlparse(url.replace("postgresql+psycopg://", "postgresql://")).path.lstrip("/")
    if not db_name.endswith("_test"):
        raise RuntimeError(
            f"Refusing destructive tests against non-test database '{db_name}'. "
            "TEST_DATABASE_URL must target a database ending with '_test'."
        )
    return url


def test_privacy_defaults_and_redaction() -> None:
    raw = "My email is alice@example.com, card 4111 2222 3333 4444, phone 555-123-4567."
    meta = extract_text_metadata(raw)
    assert len(meta.text_sha256) == 64
    assert meta.char_count == len(raw)
    assert meta.word_count == 11
    assert prepare_stored_text(raw, store_raw_text=False) is None

    redacted = redact_for_demo(raw)
    assert "alice@example.com" not in redacted
    assert "4111" not in redacted
    assert "555-123-4567" not in redacted
    assert "[EMAIL]" in redacted
    assert neutralize_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert neutralize_csv_cell("normal text") == "normal text"


def test_lifecycle_transitions_and_oos_never_rejected() -> None:
    assert initial_status_for_action("auto_handle") == "auto_handled"
    assert initial_status_for_action("clarify_with_top_k") == "pending_clarification"
    assert initial_status_for_action("human_escalate") == "pending_human_review"
    assert initial_status_for_action("suspected_oos_review") == "pending_oos_review"

    validate_status_transition("pending_oos_review", "resolved")
    validate_status_transition("pending_human_review", "corrected")
    validate_status_transition("corrected", "resolved")
    with pytest.raises(ValueError, match="Invalid ticket status transition"):
        validate_status_transition("resolved", "pending_human_review")


def test_triage_validation_db_outage_and_inference_failure() -> None:
    base = load_settings()
    cfg = type(base)(
        **{
            **base.__dict__,
            "database_url": None,
            "autoload_model": False,
            "store_raw_text": False,
        }
    )

    # 1. Invalid inputs return 422 without echoing sensitive text.
    app = create_app(settings=cfg, predictor=_FakePredictor())
    with TestClient(app) as client:
        r_empty = client.post("/api/v1/triage", json={"text": "   "})
        assert r_empty.status_code == 422
        assert r_empty.json()["error"]["code"] == "validation_error"

        secret_msg = "x" * 2005
        r_big = client.post("/api/v1/triage", json={"text": secret_msg})
        assert r_big.status_code == 422
        assert secret_msg not in r_big.text

        # 2. persist_ticket=False succeeds even when DB is down.
        r_nopersist = client.post(
            "/api/v1/triage",
            json={"text": "How do I activate my card?", "persist_ticket": False},
        )
        assert r_nopersist.status_code == 200
        assert r_nopersist.json()["ticket_id"] is None
        assert r_nopersist.json()["raw_text_stored"] is False

        # 3. persist_ticket=True returns 503 cleanly when DB unavailable.
        r_dbdown = client.post(
            "/api/v1/triage",
            json={"text": "How do I activate my card?", "persist_ticket": True},
        )
        assert r_dbdown.status_code == 503
        assert "DATABASE_URL" not in r_dbdown.text

    # 4. Inference failure returns 503 and does not return a fake ticket.
    app_fail = create_app(settings=cfg, predictor=_FakePredictor(fail=True))
    with TestClient(app_fail) as client:
        r_fail = client.post(
            "/api/v1/triage",
            json={"text": "How do I activate my card?", "persist_ticket": False},
        )
        assert r_fail.status_code == 503


def _assert_test_database_connected(engine: Any) -> None:
    """Double-check live server database name ends with '_test' before destructive ops."""
    with engine.connect() as conn:
        current_db = str(conn.exec_driver_sql("SELECT current_database()").scalar_one())
    if not current_db.endswith("_test"):
        raise RuntimeError(f"Refusing destructive operation on non-test database '{current_db}'.")


def test_safe_test_pg_url_rejects_application_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "TEST_DATABASE_URL",
        "postgresql+psycopg://intentfit_app:pw@127.0.0.1:5432/intentfit",
    )
    with pytest.raises(RuntimeError, match="non-test database"):
        _get_safe_test_pg_url()


def test_postgresql_migrations_lifecycle_rollback_and_live_triage() -> None:
    pg_url = _get_safe_test_pg_url()
    if pg_url is None:
        pytest.skip("TEST_DATABASE_URL not configured; skipping live PostgreSQL tests.")

    alembic_cfg = Config(str(ROOT_DIR / "alembic.ini"))
    alembic_cfg.attributes["db_url"] = pg_url

    # Reproducible upgrade -> downgrade -> upgrade verification on isolated *_test DB.
    command.upgrade(alembic_cfg, "head")
    eng_clean = build_engine(pg_url)
    try:
        _assert_test_database_connected(eng_clean)
        with eng_clean.begin() as conn:
            conn.exec_driver_sql(
                "TRUNCATE TABLE ticket_reviews, tickets, batches, routing_config_history"
            )
    finally:
        eng_clean.dispose()
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")

    engine = build_engine(pg_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"batches", "tickets", "ticket_reviews", "routing_config_history"}.issubset(tables)

        base = load_settings()
        cfg = type(base)(
            **{
                **base.__dict__,
                "database_url": pg_url,
                "store_raw_text": False,
                "autoload_model": False,
            }
        )
        db = DatabaseManager(cfg, engine=engine)

        # Transaction rollback check: invalid check constraint must not leave partial rows.
        with pytest.raises(IntegrityError), db.session_scope() as session:
            session.add(
                Batch(
                    source_filename="bad.csv",
                    file_format="xml",  # violates ck_batches_file_format
                    total_rows=1,
                    processed_rows=0,
                    failed_rows=1,
                    policy_id="POLICY-BALANCED-980",
                    high_risk_protection_enabled=False,
                    status="failed",
                )
            )
            session.flush()
        with db.session_scope() as session:
            assert session.scalars(select(Batch)).all() == []

        # Real offline inference + persistence + privacy default + hot policy swap.
        svc = InferenceService(cfg)
        svc.load()
        assert svc.is_loaded is True
        app = create_app(settings=cfg, predictor=svc._predictor, db_engine=engine)
        with TestClient(app) as client:
            assert client.get("/api/v1/ready").status_code == 200
            r_post = client.post(
                "/api/v1/triage",
                json={"text": "My new debit card arrived today, how do I activate it?"},
            )
            assert r_post.status_code == 200
            tid = r_post.json()["ticket_id"]
            assert tid is not None
            assert r_post.json()["raw_text_stored"] is False

            r_get = client.get(f"/api/v1/tickets/{tid}")
            assert r_get.status_code == 200
            fetched = r_get.json()
            assert fetched["stored_text"] is None
            assert fetched["predicted_intent"] == r_post.json()["predicted_intent"]
            assert fetched["policy_id"] == "POLICY-BALANCED-980"

            # Lifecycle transition + review audit + config history check.
            with db.session_scope() as session:
                t = session.get(Ticket, tid)
                assert t is not None
                rev = transition_ticket_status(
                    session,
                    ticket=t,
                    decision="correct",
                    new_intent="card_arrival",
                    new_team="cards_fulfillment",
                    reviewer_note="PG integration test correction.",
                )
                assert rev.decision == "correct"
                assert session.get(TicketReview, rev.review_id) is not None
                pol = app.state.inference.apply_policy(
                    mode="strict", high_risk_protection_enabled=True
                )
                rec = record_config_change(
                    session,
                    mode="strict",
                    policy_id=pol.policy_id,
                    high_risk_protection_enabled=True,
                    effective_thresholds=app.state.inference.effective_thresholds_snapshot(),
                )
                assert session.get(RoutingConfigHistory, rec.change_id) is not None

            # Opt-in redacted persistence check.
            with db.session_scope() as session:
                pred = svc._predict_sync("Email me at test@example.com about my card arrival.")
                t_opt = create_ticket_from_inference(
                    session,
                    raw_text="Email me at test@example.com about my card arrival.",
                    prediction=pred,
                    policy_mode="strict",
                    high_risk_protection_enabled=True,
                    effective_thresholds=svc.effective_thresholds_snapshot(),
                    store_raw_text=True,
                )
                assert t_opt.stored_text is not None
                assert "test@example.com" not in t_opt.stored_text
                assert "[EMAIL]" in t_opt.stored_text
    finally:
        engine.dispose()
