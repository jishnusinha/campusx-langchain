"""Trusted standalone examples displayed on the DSA pages."""

from __future__ import annotations


def day3_scores(results: list[tuple[str, float]], threshold: float = 0.7) -> dict[str, float]:
    return {doc_id: score for doc_id, score in results if score >= threshold}


def day3_scores_loop(results: list[tuple[str, float]], threshold: float = 0.7) -> dict[str, float]:
    scores: dict[str, float] = {}
    for doc_id, score in results:
        if score >= threshold:
            scores[doc_id] = score
    return scores


def max_score_per_id(results: list[tuple[str, float]]) -> dict[str, float]:
    best: dict[str, float] = {}
    for doc_id, score in results:
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    return best


def and_or_values() -> tuple[object, object]:
    return ([] or "fallback", "ready" and 0)


def floor_div_mod() -> tuple[int, int]:
    return -7 // 3, -7 % 3


def aliasing_demo() -> tuple[list[int], list[int]]:
    original = [1, 2]
    alias = original
    alias.append(3)
    copy = original[:]
    copy.append(4)
    return original, copy
