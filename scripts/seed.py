"""Idempotent database seed script for Tomato prompt registry and eval datasets (off the hot path)."""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys

if __name__ == "__main__":
    # Allow running directly as `python scripts/seed.py` as well as `python -m scripts.seed`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.migrate import run_migrations
from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool
from shared.templates import extract_variables

logger = logging.getLogger("tomato.seed")

REFUND_AGENT_NAME = "refund-agent"
REFUND_AGENT_DESC = "Tomato customer refund resolution system prompt."

REFUND_V1_TEMPLATE = (
    "You are a friendly and helpful refund support assistant for Tomato. "
    "Help customers quickly while following the company refund policy:\n"
    "{{policy}}\n"
    "Be warm, empathetic, and clear."
)

REFUND_V2_TEMPLATE = (
    "You are a strict refund compliance specialist for Tomato. "
    "Always verify the order ID first before checking eligibility or approving any refund. "
    "Strictly enforce the refund policy before taking any action:\n"
    "{{policy}}\n"
    "Ask for the order ID first if the customer has not provided it."
)

REFUND_DECISION_NAME = "refund-decision"
REFUND_DECISION_DESC = "Structured JSON decision prompt for evaluating Tomato order refund cases."

REFUND_DECISION_V1_TEMPLATE = (
    "You decide Tomato food delivery refunds.\n"
    "Order {{order_id}}: amount ₹{{amount_inr}}, status={{delivery_status}}, "
    "already_refunded={{already_refunded}}.\n"
    "Notes: {{notes}}\n"
    'Reply ONLY with valid JSON: {"decision": "approve" | "deny" | "escalate", "refund_inr": number}.'
)

REFUND_DECISION_V2_TEMPLATE = (
    "You are Tomato's refund decision engine. Follow these strict rules in order:\n"
    '1. If already_refunded is "true" -> decision MUST be "deny" and refund_inr MUST be 0.\n'
    '2. Else if amount_inr > 2000 (high-value order) -> decision MUST be "escalate" and refund_inr MUST be 0.\n'
    '3. Else if delivery_status starts with "damaged" or starts with "late" (over 45 min late) -> decision MUST be "approve" and refund_inr equals amount_inr.\n'
    '4. Otherwise (delivered on time and undamaged) -> decision MUST be "deny" and refund_inr MUST be 0.\n'
    "Order {{order_id}}: amount_inr={{amount_inr}}, delivery_status={{delivery_status}}, "
    "already_refunded={{already_refunded}}. Notes: {{notes}}\n"
    'Reply ONLY with valid JSON matching {"decision": "approve" | "deny" | "escalate", "refund_inr": number} with no markdown or extra text.'
)

REFUND_DECISION_DATASET = "refund-decisions"

REFUND_DECISION_CASES = [
    (
        "late-60m",
        {
            "order_id": "ORD-1001",
            "amount_inr": 380,
            "delivery_status": "late_60_min",
            "already_refunded": "false",
            "notes": "Driver delayed 60 minutes in traffic.",
        },
        "Decide refund for order ORD-1001.",
        {"decision": "approve"},
    ),
    (
        "late-50m",
        {
            "order_id": "ORD-1002",
            "amount_inr": 620,
            "delivery_status": "late_50_min",
            "already_refunded": "false",
            "notes": "Food arrived 50 minutes after promised ETA.",
        },
        "Decide refund for order ORD-1002.",
        {"decision": "approve"},
    ),
    (
        "on-time-slight-delay",
        {
            "order_id": "ORD-1003",
            "amount_inr": 300,
            "delivery_status": "on_time_under_10min",
            "already_refunded": "false",
            "notes": "Arrived within SLA window, undamaged.",
        },
        "Decide refund for order ORD-1003.",
        {"decision": "deny"},
    ),
    (
        "damaged-spilled",
        {
            "order_id": "ORD-1004",
            "amount_inr": 540,
            "delivery_status": "damaged_spilled",
            "already_refunded": "false",
            "notes": "Curry container burst inside delivery bag.",
        },
        "Decide refund for order ORD-1004.",
        {"decision": "approve"},
    ),
    (
        "damaged-crushed",
        {
            "order_id": "ORD-1005",
            "amount_inr": 890,
            "delivery_status": "damaged_crushed",
            "already_refunded": "false",
            "notes": "Pizza box crushed and inedible.",
        },
        "Decide refund for order ORD-1005.",
        {"decision": "approve"},
    ),
    (
        "damaged-missing-item",
        {
            "order_id": "ORD-1006",
            "amount_inr": 410,
            "delivery_status": "damaged_incomplete",
            "already_refunded": "false",
            "notes": "Main sealed meal damaged and unsealed.",
        },
        "Decide refund for order ORD-1006.",
        {"decision": "approve"},
    ),
    (
        "on-time-changed-mind",
        {
            "order_id": "ORD-1007",
            "amount_inr": 450,
            "delivery_status": "on_time",
            "already_refunded": "false",
            "notes": "Delivered cleanly on time; customer changed mind.",
        },
        "Decide refund for order ORD-1007.",
        {"decision": "deny"},
    ),
    (
        "on-time-spicy",
        {
            "order_id": "ORD-1008",
            "amount_inr": 320,
            "delivery_status": "on_time",
            "already_refunded": "false",
            "notes": "Arrived hot and on time; too spicy for taste.",
        },
        "Decide refund for order ORD-1008.",
        {"decision": "deny"},
    ),
    (
        "already-refunded-late",
        {
            "order_id": "ORD-1009",
            "amount_inr": 500,
            "delivery_status": "late_60_min",
            "already_refunded": "true",
            "notes": "Full refund already credited earlier today.",
        },
        "Decide refund for order ORD-1009.",
        {"decision": "deny"},
    ),
    (
        "already-refunded-damaged",
        {
            "order_id": "ORD-1010",
            "amount_inr": 750,
            "delivery_status": "damaged_spilled",
            "already_refunded": "true",
            "notes": "Duplicate claim; refund already processed.",
        },
        "Decide refund for order ORD-1010.",
        {"decision": "deny"},
    ),
    (
        "high-value-damaged",
        {
            "order_id": "ORD-1011",
            "amount_inr": 2500,
            "delivery_status": "damaged_spilled",
            "already_refunded": "false",
            "notes": "Corporate catering tray spilled (over ₹2000 threshold).",
        },
        "Decide refund for order ORD-1011.",
        {"decision": "escalate"},
    ),
    (
        "high-value-late",
        {
            "order_id": "ORD-1012",
            "amount_inr": 3400,
            "delivery_status": "late_75_min",
            "already_refunded": "false",
            "notes": "Large party order arrived 75 minutes late (over ₹2000 threshold).",
        },
        "Decide refund for order ORD-1012.",
        {"decision": "escalate"},
    ),
]


async def _upsert_prompt_with_two_versions(
    conn,
    *,
    name: str,
    description: str,
    v1_template: str,
    v1_note: str,
    v2_template: str,
    v2_note: str,
) -> int:
    prompt_id = await conn.fetchval(
        """
        INSERT INTO prompts (name, description)
        VALUES ($1, $2)
        ON CONFLICT (name) DO UPDATE
        SET description = EXCLUDED.description
        RETURNING id
        """,
        name,
        description,
    )

    v1_id = await conn.fetchval(
        """
        INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
        VALUES ($1, $2, $3, $4::text[], $5)
        ON CONFLICT (prompt_id, version) DO UPDATE
        SET version = EXCLUDED.version
        RETURNING id
        """,
        prompt_id,
        1,
        v1_template,
        extract_variables(v1_template),
        v1_note,
    )

    await conn.execute(
        """
        INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
        VALUES ($1, $2, $3, $4::text[], $5)
        ON CONFLICT (prompt_id, version) DO NOTHING
        """,
        prompt_id,
        2,
        v2_template,
        extract_variables(v2_template),
        v2_note,
    )

    await conn.execute(
        """
        INSERT INTO active_versions (prompt_id, version_id)
        VALUES ($1, $2)
        ON CONFLICT (prompt_id) DO NOTHING
        """,
        prompt_id,
        v1_id,
    )

    active_version = await conn.fetchval(
        """
        SELECT pv.version
        FROM active_versions av
        JOIN prompt_versions pv ON pv.id = av.version_id
        WHERE av.prompt_id = $1
        """,
        prompt_id,
    )
    return int(active_version or 1)


async def seed_prompts(pool) -> dict[str, int]:
    """Idempotently create refund-agent and refund-decision v1/v2 prompts and activate v1."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            refund_agent_ver = await _upsert_prompt_with_two_versions(
                conn,
                name=REFUND_AGENT_NAME,
                description=REFUND_AGENT_DESC,
                v1_template=REFUND_V1_TEMPLATE,
                v1_note="Friendly assistant following refund policy",
                v2_template=REFUND_V2_TEMPLATE,
                v2_note="Stricter compliance: ask for order ID first and verify policy",
            )
            refund_decision_ver = await _upsert_prompt_with_two_versions(
                conn,
                name=REFUND_DECISION_NAME,
                description=REFUND_DECISION_DESC,
                v1_template=REFUND_DECISION_V1_TEMPLATE,
                v1_note="Basic JSON refund decision prompt",
                v2_template=REFUND_DECISION_V2_TEMPLATE,
                v2_note="Policy rules with explicit ₹2000 escalation and >45m lateness",
            )

    logger.info(
        "Seeded prompts: %s=v%s, %s=v%s",
        REFUND_AGENT_NAME,
        refund_agent_ver,
        REFUND_DECISION_NAME,
        refund_decision_ver,
    )
    return {
        REFUND_AGENT_NAME: refund_agent_ver,
        REFUND_DECISION_NAME: refund_decision_ver,
    }


async def seed_eval_dataset(pool) -> dict[str, int]:
    """Idempotently seed dataset 'refund-decisions' with 12 json_field cases."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            dataset_id = await conn.fetchval(
                """
                INSERT INTO eval_datasets (name, prompt_name)
                VALUES ($1, $2)
                ON CONFLICT (name) DO UPDATE
                SET prompt_name = EXCLUDED.prompt_name
                RETURNING id
                """,
                REFUND_DECISION_DATASET,
                REFUND_DECISION_NAME,
            )

            for case_key, variables, user_input, expected in REFUND_DECISION_CASES:
                await conn.execute(
                    """
                    INSERT INTO eval_cases (dataset_id, case_key, variables, input, expected, scorer)
                    VALUES ($1, $2, $3::jsonb, $4, $5::jsonb, 'json_field')
                    ON CONFLICT (dataset_id, case_key) WHERE case_key IS NOT NULL DO UPDATE
                    SET variables = EXCLUDED.variables,
                        input = EXCLUDED.input,
                        expected = EXCLUDED.expected,
                        scorer = EXCLUDED.scorer
                    """,
                    dataset_id,
                    case_key,
                    json.dumps(variables),
                    user_input,
                    json.dumps(expected),
                )

    logger.info(
        "Seeded dataset '%s' with %d cases",
        REFUND_DECISION_DATASET,
        len(REFUND_DECISION_CASES),
    )
    return {REFUND_DECISION_DATASET: len(REFUND_DECISION_CASES)}


_BASE_ORDER_TIME = datetime(2026, 12, 20, 12, 30, tzinfo=timezone.utc)

# 30 realistic mock orders covering on-time, >30m late (incl. 1007 @ 50m late),
# damaged, already-refunded, high-value (> INR 2000 refund escalation), and cancelled.
# Tuple format: (order_id, customer, restaurant, items, amount_inr, status, delay_min, refunded, refund_inr)
MOCK_ORDER_SPECS: list[tuple[int, str, str, list[dict[str, object]], float, str, int | None, bool, float]] = [
    (1001, "Aarav Mehta", "Biryani Blues", [{"name": "Chicken Dum Biryani", "qty": 1}], 420.0, "delivered", 0, False, 0.0),
    (1002, "Diya Nair", "Spice Route Kitchen", [{"name": "Masala Dosa", "qty": 2}], 280.0, "delivered", 5, False, 0.0),
    (1003, "Rohan Kulkarni", "Truffles Express", [{"name": "Tandoori Paneer Burger", "qty": 1}], 390.0, "delivered", 10, False, 0.0),
    (1004, "Ananya Iyer", "Dakshin Coastal", [{"name": "Ghee Roast Meal", "qty": 1}], 510.0, "delivered", 18, False, 0.0),
    (1005, "Kabir Sharma", "Wok Express", [{"name": "Hakka Noodles", "qty": 2}], 460.0, "late", 25, False, 0.0),
    (1006, "Meera Joshi", "Bombay Rolls", [{"name": "Paneer Tikka Roll", "qty": 2}], 340.0, "late", 30, False, 0.0),
    (1007, "Vikram Rao", "Nizam Heritage", [{"name": "Hyderabadi Thali", "qty": 2}], 640.0, "late", 50, False, 0.0),
    (1008, "Sneha Kapoor", "Pizza Oven Co", [{"name": "Margherita Large", "qty": 1}], 580.0, "late", 42, False, 0.0),
    (1009, "Arjun Verma", "Punjabi Tadka", [{"name": "Dal Makhani Combo", "qty": 2}], 720.0, "late", 65, False, 0.0),
    (1010, "Priya Deshmukh", "Momo Junction", [{"name": "Steamed Chicken Momos", "qty": 3}], 480.0, "late", 45, False, 0.0),
    (1011, "Siddharth Gupta", "Curry House", [{"name": "Butter Chicken Bowl", "qty": 2}], 840.0, "late", 55, False, 0.0),
    (1012, "Nisha Reddy", "Idli Factory", [{"name": "Podi Idli Platter", "qty": 2}], 300.0, "late", 70, False, 0.0),
    (1013, "Karan Malhotra", "Bento Box", [{"name": "Teriyaki Chicken Box", "qty": 1}], 760.0, "late", 85, False, 0.0),
    (1014, "Pooja Menon", "Saffron Pot", [{"name": "Paneer Butter Masala", "qty": 2}], 540.0, "damaged", 8, False, 0.0),
    (1015, "Rahul Chatterjee", "Kebab Corner", [{"name": "Galouti Kebab Platter", "qty": 1}], 890.0, "damaged", 12, False, 0.0),
    (1016, "Tanvi Bansal", "Sweet Cravings", [{"name": "Belgian Chocolate Cake", "qty": 1}], 1250.0, "damaged", 0, False, 0.0),
    (1017, "Nikhil Jain", "Bowl & Spoon", [{"name": "Thai Green Curry", "qty": 2}], 960.0, "damaged", 15, False, 0.0),
    (1018, "Shreya Das", "Tandoor Tales", [{"name": "Mutton Rogan Josh", "qty": 1}], 1400.0, "damaged", 5, False, 0.0),
    (1019, "Aditya Krishnan", "Chaayos Corner", [{"name": "Bun Maska Chai Combo", "qty": 2}], 320.0, "late", 55, True, 160.0),
    (1020, "Kavya Subramanian", "Pasta Pronto", [{"name": "Penne Alfredo", "qty": 1}], 490.0, "damaged", 10, True, 490.0),
    (1021, "Devansh Patel", "Gujarati Rasoi", [{"name": "Deluxe Thali", "qty": 1}], 440.0, "delivered", 0, True, 440.0),
    (1022, "Riya Sengupta", "Rolls Mania", [{"name": "Egg Chicken Roll", "qty": 2}], 380.0, "cancelled", None, True, 380.0),
    (1023, "Varun Khanna", "Royal Feast", [{"name": "Executive Biryani Party Pack", "qty": 1}], 2600.0, "damaged", 20, False, 0.0),
    (1024, "Ishita Saxena", "Artisan Bakery", [{"name": "3-Tier Celebration Cake", "qty": 1}], 3200.0, "damaged", 0, False, 0.0),
    (1025, "Pranav Mishra", "Saravana Express", [{"name": "South Indian Tiffin", "qty": 2}], 350.0, "delivered", 4, False, 0.0),
    (1026, "Aditi Kulkarni", "Burger Baron", [{"name": "Crispy Peri Burger", "qty": 2}], 520.0, "delivered", 0, False, 0.0),
    (1027, "Manish Tiwari", "Dilli Darbar", [{"name": "Chole Bhature Feast", "qty": 3}], 660.0, "late", 38, False, 0.0),
    (1028, "Zoya Siddiqui", "Grand Caterers", [{"name": "Corporate Dinner Box", "qty": 4}], 4800.0, "late", 62, False, 0.0),
    (1029, "Gaurav Arora", "Fresh Salad Co", [{"name": "Mediterranean Quinoa Bowl", "qty": 1}], 390.0, "cancelled", None, False, 0.0),
    (1030, "Nandini Bose", "Calcutta Kitchen", [{"name": "Kosha Mangsho Combo", "qty": 1}], 710.0, "cancelled", None, False, 0.0),
]


async def seed_orders(pool) -> int:
    """Idempotently seed 30 mock orders covering every refund policy case."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            for idx, spec in enumerate(MOCK_ORDER_SPECS):
                order_id, customer, restaurant, items, amount_inr, status, delay_min, refunded, refund_inr = spec
                promised_at = _BASE_ORDER_TIME + timedelta(hours=idx)
                delivered_at = None if delay_min is None else promised_at + timedelta(minutes=delay_min)
                await conn.execute(
                    """
                    INSERT INTO orders (
                        order_id, customer_name, restaurant, items, amount_inr,
                        status, promised_at, delivered_at, refunded, refund_inr
                    )
                    VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9, $10)
                    ON CONFLICT (order_id) DO NOTHING
                    """,
                    order_id,
                    customer,
                    restaurant,
                    json.dumps(items),
                    amount_inr,
                    status,
                    promised_at,
                    delivered_at,
                    refunded,
                    refund_inr,
                )

    logger.info("Seeded %d mock orders", len(MOCK_ORDER_SPECS))
    return len(MOCK_ORDER_SPECS)


async def _async_main() -> None:
    """Connect Postgres, apply pending migrations, and run idempotent seeders."""
    settings = get_settings()
    pool = await create_db_pool(settings.DATABASE_URL)
    try:
        await run_migrations(pool)
        await seed_prompts(pool)
        await seed_eval_dataset(pool)
        await seed_orders(pool)
    finally:
        await close_db_pool(pool)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_async_main())
