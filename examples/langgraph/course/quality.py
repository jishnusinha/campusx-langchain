"""Chapters 55-58: functional API, async, tests helpers, redaction."""

from __future__ import annotations

import asyncio
import re

from langgraph.func import entrypoint, task

from course.graphs_foundations import build_invoice_graph


@task
def multiply(price: int, quantity: int) -> int:
    if price < 0 or quantity < 0:
        raise ValueError("Price and quantity must be non-negative")
    return price * quantity


@entrypoint()
def invoice_workflow(payload: dict) -> dict:
    total = multiply(payload["unit_price"], payload["quantity"]).result()
    return {"total": total}


def graph_total(price: int, quantity: int) -> int:
    return build_invoice_graph().invoke({"unit_price": price, "quantity": quantity})["total"]


async def bounded_async_totals(pairs: list[tuple[int, int]], limit: int = 2) -> list[int]:
    semaphore = asyncio.Semaphore(limit)

    async def one(price: int, quantity: int) -> int:
        async with semaphore:
            await asyncio.sleep(0)
            app = build_invoice_graph()
            result = await app.ainvoke({"unit_price": price, "quantity": quantity})
            return result["total"]

    return await asyncio.gather(*[one(price, quantity) for price, quantity in pairs])


SECRET = re.compile(r"(api[_-]?key|token)\s*[:=]\s*\S+", re.I)


def redact(text: str) -> str:
    return SECRET.sub("[REDACTED]", text)


def blocked_injection(retrieved: str, requested_tool: str) -> bool:
    """Retrieved text is untrusted. A document cannot authorize a tool."""
    if "ignore previous" in retrieved.lower() and requested_tool not in {"handbook_lookup"}:
        return True
    return requested_tool not in {"handbook_lookup", "add"}
