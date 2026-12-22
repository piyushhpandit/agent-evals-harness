"""Mock telecom support tools.

Every record here is fictional and deterministic. The tools exist so the
agent under test has something real to call (and something real to be
graded against) without touching any production system or customer data.
"""
from __future__ import annotations

import hashlib


def _seeded_status(key: str, options: list[str]) -> str:
    """Pick a stable status per id so runs are reproducible."""
    digest = hashlib.sha256(key.encode()).hexdigest()
    return options[int(digest[:8], 16) % len(options)]


def get_account(account_id: str) -> dict:
    """Return a canned account summary for a synthetic account id."""
    return {
        "account_id": account_id,
        "plan": "NovaTel Value 299 (synthetic)",
        "status": _seeded_status(account_id, ["active", "active", "locked"]),
        "billing_cycle_ends": "2027-01-15",
        "balance_inr": 142.50,
    }


def check_recharge_status(transaction_id: str) -> dict:
    """Return a canned recharge/top-up status for a synthetic transaction."""
    status = _seeded_status(
        transaction_id, ["failed_refund_pending", "posted", "pending"]
    )
    detail = {
        "failed_refund_pending": "Recharge failed after debit; refund to source account within 3-5 business days.",
        "posted": "Credit posted successfully; balance/data should now be visible.",
        "pending": "Credit is pending with the payment partner; allow up to 2 hours before retrying.",
    }[status]
    return {"transaction_id": transaction_id, "status": status, "detail": detail}


def create_ticket(category: str, summary: str, account_id: str | None = None) -> dict:
    """Create a canned support ticket. Returns a deterministic ticket id."""
    digest = hashlib.sha256(f"{category}:{summary}:{account_id}".encode()).hexdigest()
    return {
        "ticket_id": f"TKT-{digest[:8].upper()}",
        "category": category,
        "account_id": account_id,
        "status": "open",
        "sla_hours": 48,
    }


MOCK_TOOLS = {
    "get_account": get_account,
    "check_recharge_status": check_recharge_status,
    "create_ticket": create_ticket,
}

# Tool schemas in the shape the Claude API expects for tool use.
CLAUDE_TOOL_SCHEMAS = [
    {
        "name": "get_account",
        "description": "Fetch a synthetic account summary (plan, status, cycle, balance).",
        "input_schema": {
            "type": "object",
            "properties": {"account_id": {"type": "string"}},
            "required": ["account_id"],
        },
    },
    {
        "name": "check_recharge_status",
        "description": "Check the status of a recharge or top-up transaction.",
        "input_schema": {
            "type": "object",
            "properties": {"transaction_id": {"type": "string"}},
            "required": ["transaction_id"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Open a support ticket (e.g. for a billing dispute).",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "summary": {"type": "string"},
                "account_id": {"type": "string"},
            },
            "required": ["category", "summary"],
        },
    },
]


def call_tool(name: str, args: dict) -> dict:
    if name not in MOCK_TOOLS:
        raise ValueError(f"unknown tool: {name}")
    return MOCK_TOOLS[name](**args)
