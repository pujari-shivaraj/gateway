"""OpenAI tool schemas and Postgres-backed executors for the Tomato refund agent (off the hot path)."""

from datetime import datetime
import json
import re
from typing import Any

from control.agent.policy import compute_late_minutes, evaluate_refund_policy, validate_refund_amount
from shared.db import fetchrow_with_retry

_DIGITS_RE = re.compile(r"\d+")

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up a Tomato food order by numeric order_id, including items, timestamps, delivery status, and refund state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Numeric order ID, for example 1007.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_policy",
            "description": "Evaluate Tomato refund eligibility, allowed INR amount, or escalation requirement for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Numeric order ID to evaluate against refund policy.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue an approved INR refund on an eligible order. Fails if policy denies or requires escalation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Numeric order ID to refund.",
                    },
                    "amount_inr": {
                        "type": "number",
                        "description": "Refund amount in INR, up to the policy maximum.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short explanation for issuing this refund.",
                    },
                },
                "required": ["order_id", "amount_inr", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Create a human support escalation ticket when a refund exceeds INR 2000 or needs manual review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Numeric order ID requiring human escalation.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Clear reason for escalating this order to human support.",
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]

GET_ORDER_SQL = """
SELECT
    order_id,
    customer_name,
    restaurant,
    items,
    amount_inr,
    status,
    promised_at,
    delivered_at,
    refunded,
    refund_inr
FROM orders
WHERE order_id = $1
"""


def _parse_order_id(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError("order_id must be an integer.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str):
        match = _DIGITS_RE.search(raw.strip())
        if match:
            return int(match.group(0))
    raise ValueError(f"Invalid order_id: {raw!r}")


def _parse_items(raw: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return []


def _serialize_order(row: Any) -> dict[str, Any]:
    data = dict(row)
    promised = data.get("promised_at")
    delivered = data.get("delivered_at")
    return {
        "order_id": int(data["order_id"]),
        "customer_name": str(data["customer_name"]),
        "restaurant": str(data["restaurant"]),
        "items": _parse_items(data.get("items")),
        "amount_inr": round(float(data["amount_inr"]), 2),
        "status": str(data["status"]),
        "promised_at": promised.isoformat() if isinstance(promised, datetime) else promised,
        "delivered_at": delivered.isoformat() if isinstance(delivered, datetime) else delivered,
        "late_minutes": compute_late_minutes(promised, delivered),
        "refunded": bool(data["refunded"]),
        "refund_inr": round(float(data.get("refund_inr") or 0.0), 2),
    }


async def tool_get_order(pool, order_id: Any) -> dict[str, Any]:
    """Fetch order details from Postgres by order_id."""
    try:
        oid = _parse_order_id(order_id)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    row = await fetchrow_with_retry(pool, GET_ORDER_SQL, oid)
    if row is None:
        return {"ok": False, "error": f"Order {oid} not found."}
    return {"ok": True, "order": _serialize_order(row)}


async def tool_check_refund_policy(pool, order_id: Any) -> dict[str, Any]:
    """Evaluate Tomato refund policy rules for order_id."""
    try:
        oid = _parse_order_id(order_id)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    row = await fetchrow_with_retry(pool, GET_ORDER_SQL, oid)
    if row is None:
        return {"ok": False, "error": f"Order {oid} not found."}

    order = _serialize_order(row)
    decision = evaluate_refund_policy(order)
    return {
        "ok": True,
        "order_id": order["order_id"],
        "status": order["status"],
        "amount_inr": order["amount_inr"],
        "late_minutes": decision.late_minutes,
        "already_refunded": order["refunded"],
        "action": decision.action,
        "eligible": decision.eligible,
        "max_refund_inr": decision.max_refund_inr,
        "recommended_refund_inr": decision.recommended_refund_inr,
        "reason": decision.reason,
    }


async def tool_issue_refund(pool, order_id: Any, amount_inr: Any, reason: Any) -> dict[str, Any]:
    """Issue a refund if and only if Tomato policy explicitly approves the requested amount."""
    try:
        oid = _parse_order_id(order_id)
        requested_amt = round(float(amount_inr), 2)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid refund arguments: {exc}"}

    clean_reason = str(reason or "").strip()
    if not clean_reason:
        return {"ok": False, "error": "A non-empty reason is required to issue a refund."}

    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                SELECT
                    order_id, customer_name, restaurant, items, amount_inr,
                    status, promised_at, delivered_at, refunded, refund_inr
                FROM orders
                WHERE order_id = $1
                FOR UPDATE
                """,
                oid,
            )
            if row is None:
                return {"ok": False, "error": f"Order {oid} not found."}

            order = _serialize_order(row)
            allowed, decision, msg = validate_refund_amount(order, requested_amt)
            if not allowed:
                return {
                    "ok": False,
                    "order_id": oid,
                    "action": decision.action,
                    "max_refund_inr": decision.max_refund_inr,
                    "error": msg,
                }

            updated = await conn.fetchrow(
                """
                UPDATE orders
                SET refunded = TRUE,
                    refund_inr = $2
                WHERE order_id = $1 AND NOT refunded
                RETURNING order_id, refunded, refund_inr
                """,
                oid,
                requested_amt,
            )
            if updated is None:
                return {
                    "ok": False,
                    "order_id": oid,
                    "action": "deny",
                    "error": f"Order #{oid} was already refunded.",
                }

    return {
        "ok": True,
        "order_id": int(updated["order_id"]),
        "refunded": bool(updated["refunded"]),
        "refund_inr": round(float(updated["refund_inr"]), 2),
        "reason": clean_reason,
        "policy_note": msg,
    }


async def tool_escalate_to_human(pool, order_id: Any, reason: Any) -> dict[str, Any]:
    """Create a human escalation ticket in Postgres for order_id."""
    try:
        oid = _parse_order_id(order_id)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    clean_reason = str(reason or "").strip() or "Escalated for manual review by Tomato refund agent."

    row = await fetchrow_with_retry(pool, GET_ORDER_SQL, oid)
    if row is None:
        return {"ok": False, "error": f"Order {oid} not found."}

    ticket_row = await fetchrow_with_retry(
        pool,
        """
        INSERT INTO tickets (order_id, reason)
        VALUES ($1, $2)
        RETURNING id, order_id, reason, created_at
        """,
        oid,
        clean_reason,
    )
    created_at = ticket_row["created_at"]
    return {
        "ok": True,
        "escalated": True,
        "ticket_id": str(ticket_row["id"]),
        "order_id": int(ticket_row["order_id"]),
        "reason": str(ticket_row["reason"]),
        "created_at": created_at.isoformat() if isinstance(created_at, datetime) else created_at,
    }


async def execute_tool_call(
    pool,
    name: str,
    raw_arguments: str | dict[str, Any] | None,
) -> dict[str, Any]:
    """Parse OpenAI tool arguments and execute the matching agent tool safely."""
    if isinstance(raw_arguments, dict):
        args = raw_arguments
    elif isinstance(raw_arguments, str) and raw_arguments.strip():
        try:
            parsed = json.loads(raw_arguments)
            args = parsed if isinstance(parsed, dict) else {}
        except ValueError as exc:
            return {"ok": False, "error": f"Malformed JSON tool arguments: {exc}"}
    else:
        args = {}

    if name == "get_order":
        return await tool_get_order(pool, args.get("order_id"))
    if name == "check_refund_policy":
        return await tool_check_refund_policy(pool, args.get("order_id"))
    if name == "issue_refund":
        return await tool_issue_refund(
            pool,
            args.get("order_id"),
            args.get("amount_inr"),
            args.get("reason"),
        )
    if name == "escalate_to_human":
        return await tool_escalate_to_human(
            pool,
            args.get("order_id"),
            args.get("reason"),
        )
    return {"ok": False, "error": f"Unknown tool '{name}'."}
