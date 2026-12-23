"""Semantic RAG evaluation formulas and RAG triad diagnostics (Chapters 97–100)."""

from __future__ import annotations

from math import isfinite
from typing import Sequence


def rank_aware_context_precision(labels: Sequence[int | bool]) -> float:
    """Teaching rank-aware contextual precision over ordered binary relevance labels."""
    relevant = 0
    weighted = 0.0
    for rank, raw in enumerate(labels, start=1):
        if type(raw) not in (int, bool) or raw not in (0, 1):
            raise ValueError("Relevance labels must be binary")
        label = 1 if raw else 0
        relevant += label
        if label:
            weighted += relevant / rank
    return weighted / relevant if relevant else 0.0


def contextual_recall(reference_claim_supported: Sequence[bool]) -> float | None:
    """Fraction of gold reference claims supported by packed context; None when no claims."""
    if not reference_claim_supported:
        return None
    return sum(1 for ok in reference_claim_supported if ok) / len(reference_claim_supported)


def claim_faithfulness(claim_verdicts: Sequence[str]) -> float | None:
    """Strict grounding score: only 'supported' passes; 'contradicted'/'insufficient' fail.

    Returns None when an answer contains zero factual claims (e.g., abstention), rather than
    silently awarding a misleading 1.0.
    """
    if not claim_verdicts:
        return None
    valid = {"supported", "contradicted", "insufficient"}
    for v in claim_verdicts:
        if v not in valid:
            raise ValueError(f"Unknown claim verdict: {v!r}")
    supported = sum(1 for v in claim_verdicts if v == "supported")
    return supported / len(claim_verdicts)


def context_relevancy(sentence_relevant_flags: Sequence[bool]) -> float | None:
    """Fraction of packed context sentences/claims that are relevant to the question."""
    if not sentence_relevant_flags:
        return None
    return sum(1 for ok in sentence_relevant_flags if ok) / len(sentence_relevant_flags)


def geval_weighted_score(
    ratings: Sequence[int | float],
    probabilities: Sequence[float],
    *,
    normalize: bool = True,
) -> dict[str, float]:
    """Compute G-Eval probability-weighted score from discrete rating tokens and probabilities."""
    if not ratings or len(ratings) != len(probabilities):
        raise ValueError("ratings and probabilities must have equal non-empty length")
    if any(not isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("probabilities must be finite and nonnegative")
    if any(not isfinite(r) for r in ratings) or len(set(ratings)) != len(ratings):
        raise ValueError("ratings must be distinct and finite")
    total_p = sum(probabilities)
    if abs(total_p - 1.0) > 1e-6:
        raise ValueError(f"probabilities must sum to 1.0 (got {total_p})")
    weighted = sum(r * p for r, p in zip(ratings, probabilities))
    out = {"weighted_score": weighted}
    if normalize:
        lo, hi = min(ratings), max(ratings)
        if hi == lo:
            raise ValueError("rating scale requires distinct min and max")
        out["normalized_0_1"] = (weighted - lo) / (hi - lo)
    return out


def triad_diagnose(
    context_rel: float,
    faithfulness: float,
    answer_rel: float,
    *,
    threshold: float = 0.75,
) -> str:
    """Return an investigation hypothesis from the RAG triad (not an automatic proof)."""
    c_hi = context_rel >= threshold
    f_hi = faithfulness >= threshold
    a_hi = answer_rel >= threshold
    if not c_hi and f_hi and a_hi:
        return "Intra-chunk noise or oversized context budget; answer is good but noisy/expensive."
    if c_hi and not f_hi and a_hi:
        return "Unsupported generation, prompt drift, or broken citation handling."
    if c_hi and f_hi and not a_hi:
        return "Generator ignored user intent or answered a different subquestion."
    if not c_hi and not f_hi and not a_hi:
        return "Joint retrieval and generation failure; inspect retrieved sources first."
    if c_hi and f_hi and a_hi:
        return "Triad healthy; still verify factual freshness, completeness, authorization, and ops."
    return "Mixed triad failure; inspect per-case packed context and atomic claims."
