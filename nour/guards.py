"""PII detection and redaction for pharmacist notes. You write this file."""
from __future__ import annotations

from datetime import date
import re

_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_VALID_GOV_CODES = frozenset(
    {f"{i:02d}" for i in range(1, 5)}
    | {f"{i:02d}" for i in range(11, 20)}
    | {f"{i:02d}" for i in range(21, 30)}
    | {f"{i:02d}" for i in range(31, 36)}
    | {"88"}
)

_NATIONAL_ID_RE = re.compile(r"(?<![0-9])([23][0-9]{13})(?![0-9])")
_PHONE_RE = re.compile(
    r"(?<![0-9+])"
    r"(?:\+2[ -]?|0[ -]?0[ -]?2[ -]?|2[ -]?)?"
    r"0[ -]?1[ -]?[0125](?:[ -]?[0-9]){8}"
    r"(?![0-9])"
)


def _is_valid_national_id(digits: str) -> bool:
    if digits[7:9] not in _VALID_GOV_CODES:
        return False
    century = 1900 if digits[0] == "2" else 2000
    year = century + int(digits[1:3])
    month = int(digits[3:5])
    day = int(digits[5:7])
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def find_pii(text: str) -> list[dict]:
    """Find Egyptian national IDs and mobile phone numbers in `text`.

    Returns a list of `{"type": "NATIONAL_ID" | "PHONE", "start": int, "end": int}`, offsets
    into the original `text`, sorted by `start`. Digits may be ASCII, Arabic-Indic (٠-٩) or
    Persian (۰-۹), in any mix within one match.

    NATIONAL_ID: exactly 14 consecutive digits not touching other digits on either side; the
    first digit is 2 or 3 (selects the century); digits 2-7 are a real calendar date YYMMDD in
    that century; digits 8-9 are a known governorate code (01-04, 11-19, 21-29, 31-35, 88). The
    14th digit is not checked.

    PHONE: an Egyptian mobile number: `0`, then `1`, then one of `0 1 2 5`, then eight more
    digits; optionally preceded by a country prefix `+2`, `002` or `2`; single spaces or dashes
    may separate digit groups; not preceded by a digit or `+` that is not part of the match, and
    not followed by a digit.

    A national ID match wins over an overlapping phone match.
    """
    if not text:
        return []

    norm = text.translate(_DIGIT_MAP)

    nid_matches: list[dict] = []
    for m in _NATIONAL_ID_RE.finditer(norm):
        if _is_valid_national_id(m.group(1)):
            nid_matches.append({"type": "NATIONAL_ID", "start": m.start(), "end": m.end()})

    phone_matches: list[dict] = []
    for m in _PHONE_RE.finditer(norm):
        p_start, p_end = m.start(), m.end()
        if any(p_start < n["end"] and n["start"] < p_end for n in nid_matches):
            continue
        phone_matches.append({"type": "PHONE", "start": p_start, "end": p_end})

    results = nid_matches + phone_matches
    results.sort(key=lambda item: item["start"])
    return results


def redact(text: str) -> tuple[str, list[dict]]:
    """Replace each PII match with `[NATIONAL_ID]` or `[PHONE]`.

    Returns `(new_text, find_pii(text))`. Text without PII comes back unchanged.
    """
    findings = find_pii(text)
    if not findings:
        return text, []

    parts: list[str] = []
    last = 0
    for item in findings:
        parts.append(text[last:item["start"]])
        parts.append(f"[{item['type']}]")
        last = item["end"]
    parts.append(text[last:])
    return "".join(parts), findings
