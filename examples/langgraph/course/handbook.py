"""Fictional handbook corpus reused from Advanced RAG Chapter 2.

Facts are invented for teaching. They are not employment advice.
"""

from __future__ import annotations

HANDBOOK = [
    {
        "id": "hr-26",
        "text": "India employees receive 20 annual leave days in 2026. Contractors use the terms in their signed contracts.",
        "access": "all",
        "department": "hr",
    },
    {
        "id": "hr-25",
        "text": "India employees received 15 annual leave days in 2025.",
        "access": "all",
        "department": "hr",
    },
    {
        "id": "eng-e403",
        "text": "E403 means an access permission failure. Request a scoped token.",
        "access": "all",
        "department": "engineering",
    },
    {
        "id": "finance-limit",
        "text": "The travel reimbursement limit is 5000 INR per day.",
        "access": "all",
        "department": "finance",
    },
    {
        "id": "eng-private",
        "text": "Project Atlas launch draft is restricted to engineering.",
        "access": "engineering",
        "department": "engineering",
    },
]


def allowed_docs(role: str) -> list[dict]:
    """Server-derived role. Never trust a role string supplied only by the browser."""
    return [doc for doc in HANDBOOK if doc["access"] in {"all", role}]


def retrieve(query: str, role: str) -> list[dict]:
    words = {part.lower() for part in query.replace("?", " ").split() if len(part) > 2}
    hits = []
    for doc in allowed_docs(role):
        text = doc["text"].lower()
        if any(word in text or word in doc["id"] for word in words):
            hits.append(doc)
    return hits


def cite(docs: list[dict]) -> list[str]:
    return [doc["id"] for doc in docs]
