"""Online trace sampling, inverse-probability weighting, and idempotent dedup (Chapter 107)."""

from __future__ import annotations

from math import fsum, isfinite
from random import Random
from sys import float_info
from typing import Any, Sequence


def deduplicate_traces(
    traces: Sequence[dict[str, Any]],
    *,
    evaluator_version: str = "online-v1",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deduplicate traces by deterministic key (run_id, evaluator_version)."""
    if not isinstance(evaluator_version, str) or not evaluator_version.strip():
        raise ValueError("evaluator_version must be a non-empty string")
    seen: set[tuple[str, str]] = set()
    kept: list[dict[str, Any]] = []
    skipped_ids: list[str] = []
    for rec in traces:
        run_id = rec.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip():
            raise ValueError("run_id must be a non-empty, trimmed string")
        key = (run_id, evaluator_version)
        if key in seen:
            skipped_ids.append(run_id)
            continue
        seen.add(key)
        kept.append(rec)
    return kept, skipped_ids


def stratified_sample_traces(
    traces: Sequence[dict[str, Any]],
    *,
    stratum_rates: dict[str, float],
    seed: int = 42,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Bernoulli sample per stratum; a budget uses a uniform reservoir of accepted traces.

    With a configured cap, the original Bernoulli rates are not final inclusion probabilities.
    No population weights are emitted. A populated zero-rate stratum also precludes estimating
    the full population. Input traces should already be deduplicated.
    """
    if max_samples is not None and (type(max_samples) is not int or max_samples < 0):
        raise ValueError("max_samples must be a nonnegative integer or None")
    for stratum, p in stratum_rates.items():
        if (type(p) not in (int, float) or not 0 <= p <= 1
                or (p > 0 and not isfinite(1.0 / p))):
            raise ValueError(f"Invalid sampling rate {p!r} for stratum {stratum!r}")
    if max_samples == 0:
        return []
    rng = Random(seed)
    reservoir_rng = Random(f"budget-reservoir:{seed}")
    reservoir: list[tuple[int, dict[str, Any]]] = []
    accepted = 0
    excluded_stratum = False
    for index, rec in enumerate(traces):
        stratum = rec.get("stratum", "standard")
        if not isinstance(stratum, str) or not stratum.strip():
            raise ValueError("stratum must be a non-empty string")
        p = stratum_rates.get(stratum, 0.1)
        excluded_stratum |= p == 0
        if rng.random() < p:
            accepted += 1
            item = dict(rec)
            item["sampling_rate"] = p if max_samples is None else None
            item["base_sampling_rate"] = p
            if max_samples is None or len(reservoir) < max_samples:
                reservoir.append((index, item))
            elif (slot := reservoir_rng.randrange(accepted)) < max_samples:
                reservoir[slot] = (index, item)
    eligible = max_samples is None and not excluded_stratum
    sampled = [item for _, item in sorted(reservoir, key=lambda pair: pair[0])]
    for item in sampled:
        item["ipw_weight"] = 1.0 / item["base_sampling_rate"] if eligible else None
        item["population_estimate_eligible"] = eligible
    return sampled


def weighted_failure_rate(sampled: Sequence[dict[str, Any]], *, failure_key: str = "status", fail_value: str = "timeout") -> float | None:
    """Return a Hájek ratio estimate, or None when full-population weighting is unavailable."""
    if not sampled or any(rec.get("population_estimate_eligible") is False for rec in sampled):
        return None
    weights = [rec.get("ipw_weight") for rec in sampled]
    if any(type(w) not in (int, float) or not 0 < w <= float_info.max for w in weights):
        return None
    if any(failure_key not in rec or rec[failure_key] is None for rec in sampled):
        return None
    scale = max(weights)  # Prevent overflow when summing large inverse probabilities.
    normalized = [w / scale for w in weights]
    fail_w = fsum(w for rec, w in zip(sampled, normalized) if rec[failure_key] == fail_value)
    return fail_w / fsum(normalized)
