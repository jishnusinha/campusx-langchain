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
    visible = []
    for document in HANDBOOK:
        access = document["access"]
        if access == "all" or access == role:
            visible.append(document)
    return visible


def retrieve(query: str, role: str) -> list[dict]:
    words = set()
    cleaned_query = query.replace("?", " ")
    for part in cleaned_query.split():
        word = part.lower()
        if len(word) > 2:
            words.add(word)

    hits = []
    for document in allowed_docs(role):
        text = document["text"].lower()
        matched = False
        for word in words:
            if word in text or word in document["id"]:
                matched = True
                break
        if matched:
            hits.append(document)
    return hits


def cite(docs: list[dict]) -> list[str]:
    citation_ids = []
    for document in docs:
        citation_ids.append(document["id"])
    return citation_ids
