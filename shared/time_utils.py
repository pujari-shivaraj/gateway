"""Asia/Kolkata timezone and date-range parsing utilities for control analytics and MCP tools (off the hot path)."""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _load_ist_timezone():
    """Return Asia/Kolkata ZoneInfo, falling back to fixed UTC+05:30 when OS tzdata is absent."""
    try:
        return ZoneInfo("Asia/Kolkata")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")


IST_TZ = _load_ist_timezone()
IST_TIMEZONE_NAME = "Asia/Kolkata"


def ist_now(now: datetime | None = None) -> datetime:
    """Return the current (or reference) datetime localized to Asia/Kolkata."""
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=IST_TZ)
    return ref.astimezone(IST_TZ)


def _is_date_only_token(token: str) -> bool:
    """True when token is a calendar keyword ('today'/'yesterday') or plain YYYY-MM-DD."""
    lowered = token.lower()
    if lowered in {"today", "yesterday"}:
        return True
    return len(token) == 10 and "T" not in token and " " not in token


def resolve_ist_date(
    raw: str | None,
    *,
    default_keyword: str = "yesterday",
    now: datetime | None = None,
) -> date:
    """Resolve 'yesterday', 'today', or YYYY-MM-DD to a calendar date in Asia/Kolkata."""
    ref_ist = ist_now(now)
    token = (raw or "").strip() or default_keyword
    lowered = token.lower()
    if lowered == "today":
        return ref_ist.date()
    if lowered == "yesterday":
        return ref_ist.date() - timedelta(days=1)
    try:
        return date.fromisoformat(token)
    except ValueError as exc:
        raise ValueError(
            f"Invalid date '{raw}'. Expected 'yesterday', 'today', or YYYY-MM-DD."
        ) from exc


def _parse_bound_value(
    raw: str,
    *,
    is_end: bool,
    now: datetime | None = None,
) -> tuple[datetime, str, bool]:
    """Parse a single date/datetime bound into (utc_dt, display_label, end_exclusive)."""
    token = raw.strip()
    if _is_date_only_token(token):
        cal_date = resolve_ist_date(token, now=now)
        day_start_ist = datetime.combine(cal_date, time.min, tzinfo=IST_TZ)
        if is_end:
            bound_utc = (day_start_ist + timedelta(days=1)).astimezone(timezone.utc)
            return bound_utc, cal_date.isoformat(), True
        return day_start_ist.astimezone(timezone.utc), cal_date.isoformat(), False

    iso_clean = token[:-1] + "+00:00" if token.endswith("Z") else token
    try:
        parsed = datetime.fromisoformat(iso_clean)
    except ValueError as exc:
        raise ValueError(
            f"Invalid date/datetime '{raw}'. Expected 'yesterday', 'today', YYYY-MM-DD, or ISO-8601."
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=IST_TZ)
    return parsed.astimezone(timezone.utc), parsed.astimezone(IST_TZ).isoformat(), False


def resolve_spend_range(
    from_raw: str | None = None,
    to_raw: str | None = None,
    *,
    now: datetime | None = None,
) -> tuple[datetime, datetime, str, str, bool]:
    """Resolve optional from/to strings in Asia/Kolkata into UTC bounds and labels.

    Returns (start_utc, end_utc, from_label, to_label, end_exclusive).
    When both are blank, defaults to yesterday in Asia/Kolkata.
    """
    clean_from = (from_raw or "").strip()
    clean_to = (to_raw or "").strip()

    if not clean_from and not clean_to:
        clean_from = "yesterday"
        clean_to = "yesterday"
    elif clean_from and not clean_to:
        if _is_date_only_token(clean_from):
            clean_to = clean_from
        else:
            clean_to = ist_now(now).isoformat()
    elif clean_to and not clean_from:
        if _is_date_only_token(clean_to):
            clean_from = clean_to
        else:
            end_utc, to_label, _ = _parse_bound_value(clean_to, is_end=True, now=now)
            start_utc = end_utc - timedelta(hours=24)
            from_label = start_utc.astimezone(IST_TZ).isoformat()
            return start_utc, end_utc, from_label, to_label, False

    start_utc, from_label, _ = _parse_bound_value(clean_from, is_end=False, now=now)
    end_utc, to_label, end_exclusive = _parse_bound_value(clean_to, is_end=True, now=now)

    if end_exclusive:
        if start_utc >= end_utc:
            raise ValueError("'from' must not be after 'to'.")
    elif start_utc > end_utc:
        raise ValueError("'from' must not be after 'to'.")

    return start_utc, end_utc, from_label, to_label, end_exclusive
