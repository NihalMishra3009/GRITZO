"""CSV/JSON parsing, validation, chunked batch inference, and safe CSV export."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from typing import Any

from backend.models import Ticket
from backend.privacy import neutralize_csv_cell


@dataclass(frozen=True)
class ParsedBatchRow:
    """One validated or failed input row from a CSV/JSON upload."""

    row_index: int
    text: str | None
    error: str | None = None


def parse_batch_upload(
    raw_bytes: bytes,
    *,
    filename: str,
    text_column: str = "text",
    max_bytes: int = 5 * 1024 * 1024,
    max_rows: int = 1000,
    max_query_chars: int = 2000,
) -> tuple[str, list[ParsedBatchRow]]:
    """Validate upload size/format and parse rows with per-row error reporting."""
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"size_limit:Upload exceeds maximum allowed size of {max_bytes} bytes.")
    if not raw_bytes:
        raise ValueError("empty_file:Uploaded file is empty.")

    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        file_format = "csv"
    elif lower_name.endswith(".json"):
        file_format = "json"
    else:
        raise ValueError("unsupported_type:Only .csv and .json batch files are supported.")

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("encoding_error:File must be valid UTF-8 encoded text.") from exc

    rows: list[ParsedBatchRow] = []
    if file_format == "csv":
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames or text_column not in reader.fieldnames:
            raise ValueError(f"missing_column:CSV is missing required column '{text_column}'.")
        for idx, item in enumerate(reader, start=1):
            if idx > max_rows:
                raise ValueError(f"row_limit:Batch exceeds maximum of {max_rows} rows.")
            val = item.get(text_column)
            rows.append(_validate_row(idx, val, max_query_chars=max_query_chars))
    else:
        try:
            payload = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid_json:Malformed JSON payload.") from exc
        if not isinstance(payload, list):
            raise ValueError("invalid_json:JSON root must be an array of strings or objects.")
        if len(payload) > max_rows:
            raise ValueError(f"row_limit:Batch exceeds maximum of {max_rows} rows.")
        for idx, item in enumerate(payload, start=1):
            if isinstance(item, str):
                rows.append(_validate_row(idx, item, max_query_chars=max_query_chars))
            elif isinstance(item, dict):
                if text_column not in item:
                    rows.append(
                        ParsedBatchRow(
                            row_index=idx,
                            text=None,
                            error=f"Missing key '{text_column}'.",
                        )
                    )
                else:
                    rows.append(
                        _validate_row(idx, item.get(text_column), max_query_chars=max_query_chars)
                    )
            else:
                rows.append(
                    ParsedBatchRow(
                        row_index=idx,
                        text=None,
                        error="Row must be a string or JSON object.",
                    )
                )

    if not rows:
        raise ValueError("empty_file:Uploaded file contains zero data rows.")
    return file_format, rows


def _validate_row(row_index: int, value: Any, *, max_query_chars: int) -> ParsedBatchRow:
    if not isinstance(value, str):
        return ParsedBatchRow(row_index=row_index, text=None, error="Message must be a string.")
    stripped = value.strip()
    if not stripped:
        return ParsedBatchRow(row_index=row_index, text=None, error="Message is empty.")
    if len(stripped) > max_query_chars:
        return ParsedBatchRow(
            row_index=row_index,
            text=None,
            error=f"Message exceeds {max_query_chars} characters.",
        )
    return ParsedBatchRow(row_index=row_index, text=stripped)


def export_tickets_to_csv(tickets: list[Ticket]) -> str:
    """Serialize ticket records to CSV with spreadsheet formula-injection protection."""
    output = io.StringIO()
    columns = [
        "ticket_id",
        "batch_id",
        "status",
        "predicted_intent",
        "final_intent",
        "support_team",
        "final_team",
        "risk_tier",
        "routing_action",
        "requires_human_review",
        "calibrated_confidence",
        "top1_top2_margin",
        "normalized_entropy",
        "energy",
        "reason_code",
        "policy_id",
        "model_id",
        "text_sha256",
        "created_at",
    ]
    writer = csv.writer(output)
    writer.writerow(columns)
    for t in tickets:
        writer.writerow(
            [
                neutralize_csv_cell(t.ticket_id),
                neutralize_csv_cell(t.batch_id or ""),
                neutralize_csv_cell(t.status),
                neutralize_csv_cell(t.predicted_intent),
                neutralize_csv_cell(t.final_intent or ""),
                neutralize_csv_cell(t.support_team),
                neutralize_csv_cell(t.final_team or ""),
                neutralize_csv_cell(t.risk_tier),
                neutralize_csv_cell(t.routing_action),
                neutralize_csv_cell(t.requires_human_review),
                round(t.calibrated_confidence, 4),
                round(t.top1_top2_margin, 4),
                round(t.normalized_entropy, 4),
                round(t.energy, 4),
                neutralize_csv_cell(t.reason_code),
                neutralize_csv_cell(t.policy_id),
                neutralize_csv_cell(t.model_id),
                neutralize_csv_cell(t.text_sha256),
                neutralize_csv_cell(t.created_at.isoformat()),
            ]
        )
    return output.getvalue()
