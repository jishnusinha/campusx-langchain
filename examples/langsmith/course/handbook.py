"""Fictional handbook facts reused from Advanced RAG Chapter 2.

These records are teaching fixtures, not employment advice.
"""

from __future__ import annotations

HANDBOOK = [
    {
        "id": "hr-26",
        "text": "India employees receive 20 annual leave days in 2026. Contractors use the terms in their signed contracts.",
        "access": "all",
    },
    {
        "id": "hr-25",
        "text": "India employees received 15 annual leave days in 2025.",
        "access": "all",
    },
    {
        "id": "finance-limit",
        "text": "The travel reimbursement limit is 5000 INR per day.",
        "access": "all",
    },
    {
        "id": "eng-private",
        "text": "Project Atlas launch draft is restricted to engineering.",
        "access": "engineering",
    },
]


def authorized_docs(role: str) -> list[dict]:
    if role not in {"learner", "engineering"}:
        raise PermissionError("unknown role")
    allowed = {"all"} if role == "learner" else {"all", "engineering"}
    return [doc for doc in HANDBOOK if doc["access"] in allowed]


def retrieve(query: str, role: str) -> list[dict]:
    words = {word.strip("?.,").lower() for word in query.split()}
    hits = []
    for doc in authorized_docs(role):
        text = doc["text"].lower()
        if any(word and word in text for word in words if len(word) > 3):
            hits.append(doc)
    return hits
