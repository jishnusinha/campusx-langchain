"""Deterministic A13 decoder checks. These do not call hosted models."""

from __future__ import annotations

A13_SNIPPETS = {
    "reducer": {
        "source": "/langgraph/foundations#ch-32",
        "input": {"observations": []},
        "output": ["A", "B"],
        "notes": "Annotated[list[str], operator.add] concatenates branch writes.",
    },
    "tool": {
        "source": "/tool-calling#binding",
        "input": {"a": 3, "b": 10},
        "output": 30,
        "notes": "@tool wraps a typed function; a bare function has no schema.",
    },
    "parallel": {
        "source": "/rag-project#lcel",
        "input": "Can you summarize the video in five bullet points?",
        "keys": ["context", "question"],
        "notes": "RunnablePassthrough keeps the original question.",
    },
    "recall": {
        "source": "/advanced-rag/production#ch-25",
        "gold": ["A", "C"],
        "retrieved": ["A", "B", "D"],
        "k": 3,
        "recall": 0.5,
        "notes": "Duplicate IDs count once. Zero relevant documents is undefined.",
    },
}


def recall_at_k(gold: list[str], retrieved: list[str], k: int) -> float:
    if not gold:
        raise ValueError("Recall@k is undefined when there are zero relevant documents")
    unique: list[str] = []
    for item in retrieved[:k]:
        if item not in unique:
            unique.append(item)
    hits = sum(1 for item in unique if item in set(gold))
    return hits / len(set(gold))


def decode_a13() -> dict:
    recall = recall_at_k(
        A13_SNIPPETS["recall"]["gold"],
        A13_SNIPPETS["recall"]["retrieved"],
        A13_SNIPPETS["recall"]["k"],
    )
    duplicate = recall_at_k(["A", "C"], ["A", "A", "B"], 3)
    return {
        "reducer_output": sorted(["A", "B"]),
        "tool_product": 3 * 10,
        "parallel_keys": ["context", "question"],
        "recall": recall,
        "duplicate_recall": duplicate,
    }
