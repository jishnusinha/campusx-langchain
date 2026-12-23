"""Reproducible paired experiment comparisons, bootstrap CIs, Wilson intervals, and McNemar helper (Ch. 105, 111)."""

from __future__ import annotations

from math import comb, isfinite, sqrt
from random import Random
from statistics import mean
from typing import Any, Sequence


def validate_comparability(baseline_run: dict[str, Any], candidate_run: dict[str, Any]) -> list[str]:
    """Ensure baseline and candidate evaluated the exact same dataset version, case IDs, and rubric."""
    issues: list[str] = []
    for field in ("mode", "split", "dataset_version", "dataset_hashes", "rubric_version", "evaluator_version", "protocol"):
        left, right = baseline_run.get(field), candidate_run.get(field)
        if not left or not right or left != right:
            issues.append(f"{field} missing or mismatched")
    for field in ("cases", "safety_cases", "agent_cases"):
        a = baseline_run.get(field, [])
        b = candidate_run.get(field, [])
        b_ids = [r.get("case_id") for r in a]
        c_ids = [r.get("case_id") for r in b]
        if not b_ids or None in b_ids or len(set(b_ids)) != len(b_ids) or b_ids != c_ids:
            issues.append(f"{field} case_id ordering/coverage mismatch ({len(b_ids)} vs {len(c_ids)} rows)")
    for key in ("recall_at_3", "rubric_pass", "faithfulness"):
        a_ids = [r["case_id"] for r in baseline_run.get("cases", []) if r.get(key) is not None]
        b_ids = [r["case_id"] for r in candidate_run.get("cases", []) if r.get(key) is not None]
        if not a_ids or a_ids != b_ids:
            issues.append(f"{key} scored case IDs missing or mismatched")
    return issues


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Seeded paired percentile bootstrap CI on per-case deltas (candidate - baseline)."""
    if not baseline_scores or len(baseline_scores) != len(candidate_scores):
        raise ValueError("Paired score lists must be non-empty and equal length")
    if n_resamples <= 0 or not 0 < alpha < 1:
        raise ValueError("Need positive resamples and 0 < alpha < 1")
    if any(not isfinite(score) for scores in (baseline_scores, candidate_scores) for score in scores):
        raise ValueError("Paired scores must be finite")
    deltas = [b - a for a, b in zip(baseline_scores, candidate_scores, strict=True)]
    rng = Random(seed)
    n = len(deltas)
    boot = sorted(mean(rng.choices(deltas, k=n)) for _ in range(n_resamples))
    lo_idx = max(0, int((alpha / 2.0) * n_resamples) - 1)
    hi_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples) - 1)
    return {
        "n": float(n),
        "mean_delta": mean(deltas),
        "ci_low": boot[lo_idx],
        "ci_high": boot[hi_idx],
    }


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for an independent binary pass rate."""
    if n <= 0 or not (0 <= successes <= n):
        raise ValueError("Require n > 0 and 0 <= successes <= n")
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_pvalue(baseline_pass: Sequence[bool], candidate_pass: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar p-value over discordant paired binary outcomes."""
    if not baseline_pass or len(baseline_pass) != len(candidate_pass):
        raise ValueError("Paired boolean lists must be non-empty and equal length")
    b_only = sum(1 for a, b in zip(baseline_pass, candidate_pass) if a and not b)
    c_only = sum(1 for a, b in zip(baseline_pass, candidate_pass) if (not a) and b)
    discordant = b_only + c_only
    if discordant == 0:
        return {"baseline_only": 0, "candidate_only": 0, "p_value": 1.0}
    k = min(b_only, c_only)
    tail = sum(comb(discordant, i) for i in range(k + 1)) * (0.5**discordant)
    return {
        "baseline_only": b_only,
        "candidate_only": c_only,
        "p_value": min(1.0, 2.0 * tail),
    }
