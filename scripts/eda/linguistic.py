"""Informal language, acronym, formatting, and heuristic typo analysis."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

QUESTION_STARTERS = {
    "who",
    "what",
    "where",
    "when",
    "why",
    "how",
    "can",
    "could",
    "will",
    "would",
    "should",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
}
# Note: "id" is intentionally excluded here and counted under DOMAIN_ACRONYMS only
# to avoid double-counting "ID" (identification) as the contraction "I'd".
MISSING_APOSTROPHE_WORDS = {
    "im",
    "ive",
    "dont",
    "cant",
    "wont",
    "didnt",
    "isnt",
    "arent",
    "wasnt",
    "werent",
    "hasnt",
    "havent",
    "hadnt",
    "doesnt",
    "wouldnt",
    "couldnt",
    "shouldnt",
    "thats",
    "whats",
    "wheres",
    "youre",
    "theyre",
    "weve",
    "youve",
    "ill",
    "youll",
    "theyll",
}
CHAT_ABBREV_WORDS = {
    "u",
    "ur",
    "urs",
    "pls",
    "plz",
    "thx",
    "ty",
    "asap",
    "btw",
    "idk",
    "acct",
    "info",
    "msg",
    "msgs",
    "thru",
    "bc",
    "yr",
    "yrs",
    "min",
    "mins",
    "hr",
    "hrs",
    "approx",
    "abt",
    "w/",
    "b/c",
}
DOMAIN_ACRONYMS = {
    "atm",
    "pin",
    "cvv",
    "cvc",
    "iban",
    "swift",
    "bic",
    "sepa",
    "id",
    "sms",
    "otp",
    "nfc",
    "eur",
    "usd",
    "gbp",
    "cad",
    "aud",
    "chf",
    "jpy",
    "fx",
    "pdf",
    "app",
    "faq",
    "uk",
    "us",
    "eu",
    "usa",
    "vat",
    "kyc",
    "apr",
}

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_ELONG_RE = re.compile(r"\b\w*([a-zA-Z])\1{2,}\w*\b")
_REPEAT_PUNCT_RE = re.compile(r"[!?]{2,}|\.{3,}")
_CURRENCY_DIGIT_RE = re.compile(r"[£$€¥]|\d+")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_INFLECTION_SUFFIXES = ("s", "es", "ed", "d", "ing", "er")


def is_edit_distance_1(a: str, b: str) -> bool:
    """Return True if two strings differ by one edit (Damerau-Levenshtein <= 1)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False

    if la > lb:
        a, b = b, a
    i = j = mismatches = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            mismatches += 1
            if mismatches > 1:
                return False
            j += 1
    return True


def _find_typo_candidates(
    word_counter: Counter[str],
    *,
    min_len: int = 5,
    min_intended_freq: int = 25,
) -> list[dict[str, Any]]:
    frequent_words = [
        w for w, c in word_counter.items() if c >= min_intended_freq and len(w) >= min_len
    ]
    freq_by_len: dict[int, list[str]] = defaultdict(list)
    for fw in frequent_words:
        freq_by_len[len(fw)].append(fw)

    candidates: list[dict[str, Any]] = []
    singletons = sorted(w for w, c in word_counter.items() if c == 1 and len(w) >= min_len)
    for sw in singletons:
        best_match: tuple[str, int] | None = None
        for length in (len(sw) - 1, len(sw), len(sw) + 1):
            for fw in freq_by_len.get(length, []):
                if sw.startswith(fw) and sw[len(fw) :] in _INFLECTION_SUFFIXES:
                    continue
                if fw.startswith(sw) and fw[len(sw) :] in _INFLECTION_SUFFIXES:
                    continue
                if is_edit_distance_1(sw, fw):
                    cnt = word_counter[fw]
                    if best_match is None or cnt > best_match[1]:
                        best_match = (fw, cnt)
        if best_match is not None:
            candidates.append(
                {
                    "token": sw,
                    "likely_intended": best_match[0],
                    "intended_freq": best_match[1],
                }
            )
    return sorted(candidates, key=lambda x: (-x["intended_freq"], x["token"]))


def analyze_informal_and_typos(texts: list[str]) -> dict[str, Any]:
    """Measure surface formatting, contractions, abbreviations, and typo candidates."""
    total = len(texts)
    counts: Counter[str] = Counter()
    missing_apos_counter: Counter[str] = Counter()
    chat_abbrev_counter: Counter[str] = Counter()
    domain_acronym_counter: Counter[str] = Counter()
    word_counter: Counter[str] = Counter()
    non_ascii_chars: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)

    def _keep(bucket: str, text: str, limit: int = 5) -> None:
        if len(examples[bucket]) < limit and text not in examples[bucket]:
            examples[bucket].append(text)

    for text in texts:
        stripped = text.strip()
        if stripped == stripped.lower() and any(c.isalpha() for c in stripped):
            counts["all_lowercase"] += 1
            _keep("all_lowercase", stripped)
        if stripped == stripped.upper() and any(c.isalpha() for c in stripped):
            counts["all_uppercase"] += 1
            _keep("all_uppercase", stripped)
        if stripped and stripped[-1] not in ".?!":
            counts["no_ending_punctuation"] += 1

        words = _WORD_RE.findall(stripped)
        lower_words = [w.lower() for w in words]
        word_counter.update(w for w in lower_words if w.isalpha())

        if lower_words and lower_words[0] in QUESTION_STARTERS and not stripped.endswith("?"):
            counts["question_word_without_qmark"] += 1
            _keep("question_without_qmark", stripped)
        if any("'" in w for w in lower_words):
            counts["has_apostrophe_contraction"] += 1

        ma_hits = [w for w in lower_words if w in MISSING_APOSTROPHE_WORDS]
        if ma_hits:
            counts["missing_apostrophe_contractions"] += 1
            missing_apos_counter.update(ma_hits)
            _keep("missing_apostrophe", stripped)

        ca_hits = [w for w in lower_words if w in CHAT_ABBREV_WORDS]
        if ca_hits:
            counts["has_chat_abbreviations"] += 1
            chat_abbrev_counter.update(ca_hits)
            _keep("chat_abbreviations", stripped)

        da_hits = [w for w in lower_words if w in DOMAIN_ACRONYMS]
        if da_hits:
            counts["has_domain_acronyms"] += 1
            domain_acronym_counter.update(da_hits)

        if _REPEAT_PUNCT_RE.search(stripped):
            counts["has_repeated_punctuation"] += 1
            _keep("repeated_punctuation", stripped)
        if _ELONG_RE.search(stripped):
            counts["has_character_elongation"] += 1
            _keep("elongation", stripped)
        if _CURRENCY_DIGIT_RE.search(stripped):
            counts["has_digits_or_currency"] += 1
            _keep("digits_or_currency", stripped)

        na_matches = _NON_ASCII_RE.findall(stripped)
        if na_matches:
            counts["has_non_ascii"] += 1
            non_ascii_chars.update(na_matches)
            _keep("non_ascii", stripped)

    typo_candidates = _find_typo_candidates(word_counter)
    typo_tokens = {item["token"] for item in typo_candidates}
    typo_examples: list[str] = []
    for text in texts:
        lw = {w.lower() for w in _WORD_RE.findall(text)}
        if lw & typo_tokens:
            typo_examples.append(text.strip())
            if len(typo_examples) >= 12:
                break

    def _entry(key: str) -> dict[str, float | int]:
        cnt = counts[key]
        pct = round(100.0 * cnt / total, 2) if total else 0.0
        return {"count": cnt, "pct": pct}

    return {
        "total_rows": total,
        "all_lowercase": _entry("all_lowercase"),
        "all_uppercase": _entry("all_uppercase"),
        "no_ending_punctuation": _entry("no_ending_punctuation"),
        "question_word_without_qmark": _entry("question_word_without_qmark"),
        "has_apostrophe_contraction": _entry("has_apostrophe_contraction"),
        "missing_apostrophe_contractions": _entry("missing_apostrophe_contractions"),
        "top_missing_apostrophe_tokens": missing_apos_counter.most_common(15),
        "has_chat_abbreviations": _entry("has_chat_abbreviations"),
        "top_chat_abbreviations": chat_abbrev_counter.most_common(15),
        "has_domain_acronyms": _entry("has_domain_acronyms"),
        "top_domain_acronyms": domain_acronym_counter.most_common(15),
        "has_repeated_punctuation": _entry("has_repeated_punctuation"),
        "has_character_elongation": _entry("has_character_elongation"),
        "has_digits_or_currency": _entry("has_digits_or_currency"),
        "has_non_ascii": _entry("has_non_ascii"),
        "top_non_ascii_chars": non_ascii_chars.most_common(10),
        "typo_candidate_token_count": len(typo_candidates),
        "typo_candidates_sample": typo_candidates[:30],
        "typo_sentence_examples": typo_examples,
        "pattern_examples": dict(examples),
    }
