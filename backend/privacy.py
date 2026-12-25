"""Privacy, redaction, and safe-export helpers for customer support text."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LONG_DIGIT_RE = re.compile(r"\b(?:\d[ -]?){11,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)"
)
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class TextAuditMetadata:
    """Non-identifying metadata persisted for every triaged query."""

    text_sha256: str
    char_count: int
    word_count: int


def hash_customer_text(text: str, *, hmac_salt: str | None = None) -> str:
    """Return 64-char hex digest (keyed HMAC-SHA256 when salt set, else SHA-256)."""
    raw_salt = hmac_salt if hmac_salt is not None else os.environ.get("INTENTFIT_HASH_SALT", "")
    salt = raw_salt.strip()
    data = text.encode("utf-8")
    if salt:
        return hmac.new(salt.encode("utf-8"), data, hashlib.sha256).hexdigest()
    return hashlib.sha256(data).hexdigest()


def extract_text_metadata(text: str) -> TextAuditMetadata:
    """Compute SHA-256 digest and basic length counts without storing raw text."""
    return TextAuditMetadata(
        text_sha256=hash_customer_text(text),
        char_count=len(text),
        word_count=len(text.split()),
    )


def redact_for_demo(text: str) -> str:
    """Mask common PII patterns when opt-in demo text retention is enabled."""
    scrubbed = _EMAIL_RE.sub("[EMAIL]", text)
    scrubbed = _LONG_DIGIT_RE.sub("[CARD_OR_ACCT]", scrubbed)
    scrubbed = _PHONE_RE.sub("[PHONE]", scrubbed)
    return scrubbed


def prepare_stored_text(text: str, *, store_raw_text: bool) -> str | None:
    """Return ``None`` by default; redacted text only when explicitly opted in."""
    if not store_raw_text:
        return None
    return redact_for_demo(text)


def neutralize_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula injection prefixes on CSV export."""
    text = "" if value is None else str(value)
    if text.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + text
    return text
