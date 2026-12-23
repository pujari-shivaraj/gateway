"""Plain-Python refund eligibility and escalation policy rules (no LLM, off the hot path)."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

LATE_GRACE_MINUTES = 30.0
LATE_REFUND_RATIO = 0.50
DAMAGED_REFUND_RATIO = 1.00
ESCALATION_REFUND_THRESHOLD_INR = 2000.0

POLICY_SUMMARY_TEXT = (
    "Tomato Refund Policy:\n"
    "1. Already refunded -> no refund (deny).\n"
    "2. Cancelled order -> no automated refund (deny).\n"
    "3. Delivered damaged -> 100% refund.\n"
    "4. Delivered late by strictly more than 30 minutes -> 50% refund.\n"
    "5. Delivered on time or <= 30 minutes late -> no refund (deny).\n"
    "6. If calculated refund exceeds ₹2000 -> escalate to human agent via ticket.\n"
    "Always inspect the order and verify policy with tools before issuing a refund or escalating."
)


@dataclass(frozen=True)
class PolicyDecision:
    """Deterministic result of checking refund rules against one order."""

    action: Literal["approve", "deny", "escalate"]
    eligible: bool
    max_refund_inr: float
    recommended_refund_inr: float
    late_minutes: float
    reason: str


def _parse_datetime(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return None


def compute_late_minutes(promised_at: Any, delivered_at: Any) -> float:
    """Return non-negative minutes elapsed between promised_at and delivered_at."""
    promised = _parse_datetime(promised_at)
    delivered = _parse_datetime(delivered_at)
    if promised is None or delivered is None:
        return 0.0
    delta_min = (delivered - promised).total_seconds() / 60.0
    return round(max(0.0, delta_min), 2)


def evaluate_refund_policy(order: Mapping[str, Any]) -> PolicyDecision:
    """Evaluate Tomato's deterministic refund policy on a normalized order record."""
    order_id = order.get("order_id")
    status = str(order.get("status") or "").strip().lower()
    amount_inr = round(float(order.get("amount_inr") or 0.0), 2)
    prior_refund = round(float(order.get("refund_inr") or 0.0), 2)
    already_refunded = bool(order.get("refunded"))
    late_minutes = compute_late_minutes(order.get("promised_at"), order.get("delivered_at"))

    if already_refunded:
        return PolicyDecision(
            action="deny",
            eligible=False,
            max_refund_inr=0.0,
            recommended_refund_inr=0.0,
            late_minutes=late_minutes,
            reason=f"Order #{order_id} has already been refunded (₹{prior_refund:.2f}).",
        )

    if status == "cancelled":
        return PolicyDecision(
            action="deny",
            eligible=False,
            max_refund_inr=0.0,
            recommended_refund_inr=0.0,
            late_minutes=late_minutes,
            reason=f"Order #{order_id} is cancelled and not eligible for automated refund.",
        )

    if status == "damaged":
        calculated = round(amount_inr * DAMAGED_REFUND_RATIO, 2)
        rule_desc = f"Order #{order_id} was delivered damaged (100% refund = ₹{calculated:.2f})."
    elif late_minutes > LATE_GRACE_MINUTES:
        calculated = round(amount_inr * LATE_REFUND_RATIO, 2)
        rule_desc = (
            f"Order #{order_id} arrived {late_minutes:.0f} minutes late "
            f"(> {LATE_GRACE_MINUTES:.0f} min threshold, 50% refund = ₹{calculated:.2f})."
        )
    else:
        return PolicyDecision(
            action="deny",
            eligible=False,
            max_refund_inr=0.0,
            recommended_refund_inr=0.0,
            late_minutes=late_minutes,
            reason=(
                f"Order #{order_id} arrived within {LATE_GRACE_MINUTES:.0f} minutes "
                f"({late_minutes:.0f} min delay); no refund is allowed."
            ),
        )

    if calculated <= 0.0:
        return PolicyDecision(
            action="deny",
            eligible=False,
            max_refund_inr=0.0,
            recommended_refund_inr=0.0,
            late_minutes=late_minutes,
            reason=f"Order #{order_id} has zero refundable amount.",
        )

    if calculated > ESCALATION_REFUND_THRESHOLD_INR:
        return PolicyDecision(
            action="escalate",
            eligible=False,
            max_refund_inr=0.0,
            recommended_refund_inr=calculated,
            late_minutes=late_minutes,
            reason=(
                f"Calculated refund ₹{calculated:.2f} exceeds the ₹{ESCALATION_REFUND_THRESHOLD_INR:.0f} "
                "automated limit and must be escalated to a human agent."
            ),
        )

    return PolicyDecision(
        action="approve",
        eligible=True,
        max_refund_inr=calculated,
        recommended_refund_inr=calculated,
        late_minutes=late_minutes,
        reason=rule_desc,
    )


def validate_refund_amount(order: Mapping[str, Any], requested_amount_inr: float) -> tuple[bool, PolicyDecision, str]:
    """Validate whether requested_amount_inr is permitted by policy for order."""
    decision = evaluate_refund_policy(order)
    if decision.action != "approve":
        return False, decision, decision.reason

    amount = round(float(requested_amount_inr), 2)
    if amount <= 0.0:
        return False, decision, "Refund amount must be greater than ₹0."
    if amount > decision.max_refund_inr:
        return (
            False,
            decision,
            f"Requested refund ₹{amount:.2f} exceeds policy maximum ₹{decision.max_refund_inr:.2f}.",
        )
    return True, decision, decision.reason
