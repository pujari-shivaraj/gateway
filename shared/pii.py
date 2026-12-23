"""PII redaction helpers with Verhoeff Aadhaar validation (hot path on outbound messages and off hot path for traces/logs)."""

from copy import deepcopy
import re
from typing import Any

# Standard dihedral group D5 Verhoeff tables used by Indian UIDAI Aadhaar numbers.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

# Strictly ordered patterns: EMAIL -> AADHAAR -> PAN -> PHONE.
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
_AADHAAR_RE = re.compile(
    r"(?<!\d-)(?<![A-Za-z0-9_])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![A-Za-z0-9_])(?!-\d)"
)
_PAN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]{5}\d{4}[A-Za-z](?![A-Za-z0-9_])")
_PHONE_RE = re.compile(
    r"(?<!\d\.)(?<!\d-)(?<![A-Za-z0-9_+])"
    r"(?P<prefix>(?:\+91|91|0)[ -]?)?"
    r"(?P<body>[6-9](?:\d{9}|\d{1,4}(?:[ -]\d{2,8}){1,4}))"
    r"(?![A-Za-z0-9_])(?!-\d)"
)


def verhoeff_valid(digits: str) -> bool:
    """Return True if a numeric string satisfies the Verhoeff checksum."""
    if not digits or not digits.isdigit():
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Redact EMAIL, AADHAAR, PAN, and Indian PHONE in order; return (redacted_text, counts)."""
    if not text:
        return text, {}

    counts: dict[str, int] = {}

    def _bump(kind: str) -> None:
        counts[kind] = counts.get(kind, 0) + 1

    def _sub_email(match: re.Match[str]) -> str:
        _bump("email")
        return "[EMAIL]"

    def _sub_aadhaar(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = raw.replace(" ", "").replace("-", "")
        if len(digits) == 12 and verhoeff_valid(digits):
            _bump("aadhaar")
            return "[AADHAAR]"
        return raw

    def _sub_pan(match: re.Match[str]) -> str:
        _bump("pan")
        return "[PAN]"

    def _sub_phone(match: re.Match[str]) -> str:
        body_digits = match.group("body").replace(" ", "").replace("-", "")
        if len(body_digits) != 10:
            return match.group(0)
        _bump("phone")
        return "[PHONE]"

    out = _EMAIL_RE.sub(_sub_email, text)
    out = _AADHAAR_RE.sub(_sub_aadhaar, out)
    out = _PAN_RE.sub(_sub_pan, out)
    out = _PHONE_RE.sub(_sub_phone, out)
    return out, counts


def _merge_counts(target: dict[str, int], delta: dict[str, int]) -> None:
    """Accumulate redaction counts into target dict in place."""
    for kind, count in delta.items():
        if count > 0:
            target[kind] = target.get(kind, 0) + count


def _redact_content(content: Any, counts: dict[str, int]) -> Any:
    """Redact message content strings or OpenAI content-part lists."""
    if isinstance(content, str):
        cleaned, delta = redact(content)
        _merge_counts(counts, delta)
        return cleaned

    if isinstance(content, list):
        cleaned_parts: list[Any] = []
        for part in content:
            if isinstance(part, str):
                cleaned_str, delta = redact(part)
                _merge_counts(counts, delta)
                cleaned_parts.append(cleaned_str)
            elif isinstance(part, dict):
                updated = dict(part)
                if isinstance(updated.get("text"), str):
                    cleaned_text, delta = redact(updated["text"])
                    _merge_counts(counts, delta)
                    updated["text"] = cleaned_text
                if "content" in updated and isinstance(updated["content"], (str, list)):
                    updated["content"] = _redact_content(updated["content"], counts)
                cleaned_parts.append(updated)
            else:
                cleaned_parts.append(part)
        return cleaned_parts

    return content


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Redact message string content, text parts, tool results, and historical tool_call arguments."""
    total_counts: dict[str, int] = {}
    cleaned_messages: list[dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            cleaned_messages.append(msg)
            continue

        has_nested_calls = isinstance(msg.get("tool_calls"), list) or isinstance(msg.get("function_call"), dict)
        updated = deepcopy(msg) if has_nested_calls else dict(msg)
        if "content" in updated and updated["content"] is not None:
            updated["content"] = _redact_content(updated["content"], total_counts)

        if isinstance(updated.get("tool_calls"), list):
            for tc in updated["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    cleaned_args, delta = redact(fn["arguments"])
                    _merge_counts(total_counts, delta)
                    fn["arguments"] = cleaned_args

        if isinstance(updated.get("function_call"), dict):
            fn = updated["function_call"]
            if isinstance(fn.get("arguments"), str):
                cleaned_args, delta = redact(fn["arguments"])
                _merge_counts(total_counts, delta)
                fn["arguments"] = cleaned_args

        cleaned_messages.append(updated)

    return cleaned_messages, total_counts


def redact_value(value: Any) -> Any:
    """Recursively redact PII in arbitrary JSON-like dicts/lists/strings for traces and logs."""
    if isinstance(value, str):
        return redact(value)[0]
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value
