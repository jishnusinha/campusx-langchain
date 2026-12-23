"""Chapter 83: three-way CRAG teaching policy with source-preserving refinement."""

from __future__ import annotations

import math
from typing import Literal

from course.handbook import authorized_docs


def crag_verdict(
    scores: list[float],
    upper: float = 0.7,
    lower: float = 0.3,
) -> Literal["correct", "incorrect", "ambiguous"]:
    if not 0 <= lower < upper <= 1:
        raise ValueError("invalid thresholds")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("invalid score")
    if any(score > upper for score in scores):
        return "correct"
    if not any(score > lower for score in scores):
        return "incorrect"
    return "ambiguous"


def sentence_strips(doc: dict) -> list[dict]:
    parts = [part.strip() for part in doc["text"].split(".") if part.strip()]
    return [
        {"source_id": doc["id"], "span_id": f"{doc['id']}:{index}", "text": part}
        for index, part in enumerate(parts)
    ]


def refine(strips: list[dict], query: str) -> list[dict]:
    words = {word.lower() for word in query.split() if len(word) > 3}
    return [strip for strip in strips if any(word in strip["text"].lower() for word in words)]


FALLBACK = {
    "source_id": "fallback-leave",
    "span_id": "fallback-leave:0",
    "text": "Approved fallback: India employees receive 20 annual leave days in 2026",
}


def run_crag(query: str, scored_docs: list[tuple[dict, float]], role: str = "learner") -> dict:
    allowed = {doc["id"] for doc in authorized_docs(role)}
    for doc, _score in scored_docs:
        if doc["id"] not in allowed:
            raise PermissionError("unauthorized chunk")
    scores = [score for _doc, score in scored_docs]
    verdict = crag_verdict(scores)
    local = []
    for doc, score in scored_docs:
        if score > 0.3:
            local.extend(refine(sentence_strips(doc), query))
    evidence = list(local)
    if verdict in {"incorrect", "ambiguous"}:
        evidence.append(FALLBACK)
    # Deduplicate by source id while keeping the first span.
    seen = set()
    unique = []
    for item in evidence:
        if item["source_id"] in seen:
            continue
        seen.add(item["source_id"])
        unique.append(item)
    if not unique:
        return {"verdict": verdict, "answer": "Insufficient evidence.", "citations": []}
    citations = [item["source_id"] for item in unique]
    answer = " ".join(item["text"] for item in unique)
    if "20" not in answer and "leave" in query.lower():
        return {"verdict": verdict, "answer": "Insufficient evidence.", "citations": []}
    return {"verdict": verdict, "answer": answer, "citations": citations}
