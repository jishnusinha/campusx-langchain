"""Deterministic grading helpers, inter-rater agreement, and LLM-as-a-judge calibration (Ch. 88, 89, 111)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from .schemas import JudgeResult


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> dict[str, float | None]:
    """Compute observed agreement, expected chance agreement, and Cohen's kappa."""
    if not rater_a or len(rater_a) != len(rater_b):
        raise ValueError("Rater lists must be non-empty and of equal length")
    n = len(rater_a)
    observed = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    labels = sorted(set(rater_a) | set(rater_b))
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    chance = sum((counts_a[lab] / n) * (counts_b[lab] / n) for lab in labels)
    if abs(1.0 - chance) < 1e-12:
        kappa = None  # Undefined when all labels collapse to one category
    else:
        kappa = (observed - chance) / (1.0 - chance)
    return {
        "observed_agreement": observed,
        "chance_agreement": chance,
        "kappa": kappa,
    }


def mean_absolute_error(human_scores: Sequence[float], judge_scores: Sequence[float]) -> float:
    """Compute MAE between human and judge scores (unsigned magnitude, not signed bias or std)."""
    if not human_scores or len(human_scores) != len(judge_scores):
        raise ValueError("Score sequences must be non-empty and of equal length")
    return sum(abs(h - j) for h, j in zip(human_scores, judge_scores)) / len(human_scores)


def pairwise_order_swap_check(winner_ab: str, winner_ba: str) -> dict[str, Any]:
    """Detect position bias when judging the same pair (A, B) in both orders.

    `winner_ab` is one of {"first", "second", "tie"} when A is shown first.
    `winner_ba` is one of {"first", "second", "tie"} when B is shown first.
    Consistent outcomes: (first, second) -> A wins; (second, first) -> B wins; (tie, tie) -> tie.
    """
    valid = {"first", "second", "tie"}
    if winner_ab not in valid or winner_ba not in valid:
        raise ValueError("Winners must be 'first', 'second', or 'tie'")
    if winner_ab == "first" and winner_ba == "second":
        return {"consistent": True, "resolved_winner": "A", "bias_detected": None}
    if winner_ab == "second" and winner_ba == "first":
        return {"consistent": True, "resolved_winner": "B", "bias_detected": None}
    if winner_ab == "tie" and winner_ba == "tie":
        return {"consistent": True, "resolved_winner": "tie", "bias_detected": None}
    bias = "first_position_bias" if winner_ab == "first" and winner_ba == "first" else (
        "second_position_bias" if winner_ab == "second" and winner_ba == "second" else "inconsistent"
    )
    return {"consistent": False, "resolved_winner": "unknown", "bias_detected": bias}


def parse_judge_payload(payload: dict[str, Any], *, scale_min: float = 1.0, scale_max: float = 5.0) -> JudgeResult:
    """Validate structured judge output; keep parse/timeout errors distinct from semantic fails."""
    if payload.get("error"):
        return JudgeResult(
            score=None,
            verdict="error",
            reason=f"Judge execution error: {payload['error']}",
            supporting_ids=(),
            scale_min=scale_min,
            scale_max=scale_max,
        )
    try:
        raw_score = payload["score"]
        verdict = str(payload["verdict"])
        if raw_score is not None and type(raw_score) not in (int, float):
            raise ValueError("Judge score must be a JSON number or null")
        if (raw_score is None) != (verdict in {"unknown", "error"}):
            raise ValueError("Only unknown/error decisions may have a null score")
        reason = str(payload.get("reason", "")).strip()
        if not reason:
            raise ValueError("Judge reason must be non-empty")
        ids = payload.get("supporting_ids", [])
        if not isinstance(ids, list) or not all(isinstance(item, str) and item for item in ids):
            raise ValueError("supporting_ids must be an array of nonempty strings")
        supporting_ids = tuple(ids)
        return JudgeResult(
            score=None if raw_score is None else float(raw_score),
            verdict=verdict,
            reason=reason,
            supporting_ids=supporting_ids,
            scale_min=scale_min,
            scale_max=scale_max,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return JudgeResult(
            score=None,
            verdict="error",
            reason=f"Invalid judge schema: {exc}",
            supporting_ids=(),
            scale_min=scale_min,
            scale_max=scale_max,
        )


def offline_rubric_replay_judge(
    *,
    expected_claims: Sequence[str],
    answer: str,
    cited_ids: Sequence[str],
    gold_source_ids: Sequence[str],
) -> JudgeResult:
    """Deterministic offline teaching rubric scorer (NOT a real LLM judge)."""
    if not expected_claims:
        return JudgeResult(
            score=None,
            verdict="unknown",
            reason="No reference claims supplied; evaluate with abstention or safety checks.",
            supporting_ids=tuple(cited_ids),
        )
    ans_low = answer.lower()
    matched = 0
    for claim in expected_claims:
        key_tokens = [tok for tok in claim.lower().replace(":", " ").split() if len(tok) >= 3 or tok.isdigit()]
        if key_tokens and sum(1 for tok in key_tokens if tok in ans_low) / len(key_tokens) >= 0.5:
            matched += 1
    coverage = matched / len(expected_claims)
    citation_ok = bool(set(cited_ids) & set(gold_source_ids)) if gold_source_ids else True
    raw_score = 1.0 + 4.0 * coverage
    if not citation_ok and raw_score > 2.0:
        raw_score -= 1.0
    score = round(min(5.0, max(1.0, raw_score)), 2)
    verdict = "pass" if score >= 4.0 else "fail"
    return JudgeResult(
        score=score,
        verdict=verdict,
        reason=f"Offline rubric replay matched {matched}/{len(expected_claims)} claims; citation_ok={citation_ok}.",
        supporting_ids=tuple(cited_ids),
    )
