"""Deterministic retrieval ranking metrics (Chapter 96)."""

from __future__ import annotations

from math import log2
from typing import Iterable, Sequence


def rank_metrics(gold: set[str] | Iterable[str], retrieved: Sequence[str], k: int) -> dict[str, float | int]:
    """Compute hit@k, precision@k, recall@k, reciprocal rank, and AP@k.

    Conventions:
    - Deduplicates `retrieved` preserving first-seen order before truncating to top-k.
    - Precision@k uses denominator `k` (fewer than `k` returned docs leave empty slots).
    - AP@k uses denominator `min(len(gold), k)`.
    - Raises ValueError if `k <= 0` or `gold` is empty (no-gold cases belong in an abstention slice).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("no-gold cases need separate abstention evaluation")

    ranked = list(dict.fromkeys(retrieved))[:k]
    hits = 0
    reciprocal_rank = 0.0
    precision_sum = 0.0
    for rank, source_id in enumerate(ranked, start=1):
        if source_id in gold_set:
            hits += 1
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank
            precision_sum += hits / rank

    return {
        "hit": int(hits > 0),
        "precision": hits / k,
        "recall": hits / len(gold_set),
        "rr": reciprocal_rank,
        "ap_at_k": precision_sum / min(len(gold_set), k),
    }


def dcg(relevance: Sequence[int | float]) -> float:
    """Discounted Cumulative Gain using exponential gain (2^rel - 1) / log2(rank + 1)."""
    return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(relevance))


def ndcg(
    ranked_grades: Sequence[int | float],
    all_gold_grades: Sequence[int | float],
    k: int,
) -> float | None:
    """Normalized DCG@k where ideal DCG comes from all labeled relevant items."""
    if k <= 0:
        raise ValueError("k must be positive")
    if any(g < 0 for g in list(ranked_grades) + list(all_gold_grades)):
        raise ValueError("relevance grades must be nonnegative")
    ideal = dcg(sorted(all_gold_grades, reverse=True)[:k])
    if ideal == 0.0:
        return None
    return dcg(ranked_grades[:k]) / ideal


def aggregate_retrieval_suite(
    cases: Sequence[tuple[set[str], Sequence[str]]],
    k: int,
) -> dict[str, float]:
    """Macro-average retrieval metrics across queries with non-empty gold sets."""
    if not cases:
        raise ValueError("Cannot aggregate an empty retrieval suite")
    rows = [rank_metrics(gold, retrieved, k) for gold, retrieved in cases]
    n = len(rows)
    return {
        "hit_rate": sum(r["hit"] for r in rows) / n,
        "precision_at_k": sum(r["precision"] for r in rows) / n,
        "recall_at_k": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        "map_at_k": sum(r["ap_at_k"] for r in rows) / n,
    }
