"""Model benchmarking harness, pass@k / majority@k, and Pareto leaderboard ranking (Ch. 90–93)."""

from __future__ import annotations

from collections import Counter
from math import comb
from typing import Any, Callable, Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k) for 1 <= k <= n, 0 <= c <= n."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Require 1 <= k <= n (got n={n}, k={k})")
    if c < 0 or c > n:
        raise ValueError(f"Require 0 <= c <= n (got n={n}, c={c})")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def majority_vote(predictions: Sequence[str | None]) -> str | None:
    """Return the most frequent non-None extracted prediction (ties broken deterministically)."""
    valid = [p for p in predictions if p is not None]
    if not valid:
        return None
    counts = Counter(valid)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def macro_micro_accuracy(subject_results: dict[str, Sequence[bool]]) -> dict[str, float]:
    """Compute both macro-average (unweighted across subjects) and micro-average (pooled items)."""
    if not subject_results or any(len(v) == 0 for v in subject_results.values()):
        raise ValueError("Every subject must contain at least one graded item")
    subject_accs = {subj: sum(1 for ok in items if ok) / len(items) for subj, items in subject_results.items()}
    total_correct = sum(sum(1 for ok in items if ok) for items in subject_results.values())
    total_items = sum(len(items) for items in subject_results.values())
    return {
        "macro_accuracy": sum(subject_accs.values()) / len(subject_accs),
        "micro_accuracy": total_correct / total_items,
    }


def run_benchmark_harness(
    items: Sequence[dict[str, Any]],
    model_fn: Callable[[str], str],
    extractor_fn: Callable[[str], str | None],
    *,
    model_name: str,
    task_version: str = "toy-v1",
) -> dict[str, Any]:
    """Standard-library evaluation harness separating parser failures from wrong answers."""
    if not items:
        raise ValueError("Benchmark requires at least one item")
    records: list[dict[str, Any]] = []
    correct = 0
    parse_errors = 0
    for item in items:
        raw_output = model_fn(item["prompt"])
        extracted = extractor_fn(raw_output)
        if extracted is None:
            status = "parse_error"
            parse_errors += 1
            passed = False
        else:
            passed = extracted.strip().lower() == str(item["expected"]).strip().lower()
            status = "correct" if passed else "wrong"
            if passed:
                correct += 1
        records.append({
            "case_id": item["case_id"],
            "model_name": model_name,
            "task_version": task_version,
            "raw_output": raw_output,
            "extracted": extracted,
            "expected": item["expected"],
            "status": status,
            "passed": passed,
        })
    return {
        "model_name": model_name,
        "task_version": task_version,
        "n": len(items),
        "accuracy": correct / len(items),
        "parse_error_rate": parse_errors / len(items),
        "records": records,
    }


def rank_leaderboard_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    weights: dict[str, float],
    higher_is_better: dict[str, bool],
    constraints: dict[str, tuple[str, float]] | None = None,
    already_normalized: bool = False,
) -> list[dict[str, Any]]:
    """Apply hard constraints first, normalize with explicit constant-column policy, and rank.

    When `already_normalized=True`, uses candidate values directly (e.g., 0–1 capability/speed
    scores) while still inverting lower-is-better metrics via `1 - v`.
    Constant-column policy: when max == min across surviving candidates, assign 1.0 (no artificial penalty).
    """
    constraints = constraints or {}
    eligible: list[dict[str, Any]] = []
    for cand in candidates:
        ok = True
        for metric, (op, limit) in constraints.items():
            val = float(cand[metric])
            if op == "<=" and not (val <= limit):
                ok = False
            elif op == ">=" and not (val >= limit):
                ok = False
        if ok:
            eligible.append(dict(cand))

    if not eligible:
        return []

    normed: dict[str, list[float]] = {}
    for metric in weights:
        vals = [float(c[metric]) for c in eligible]
        if already_normalized:
            normed[metric] = vals if higher_is_better.get(metric, True) else [1.0 - v for v in vals]
            continue
        lo, hi = min(vals), max(vals)
        if hi == lo:
            normed[metric] = [1.0] * len(eligible)
        elif higher_is_better.get(metric, True):
            normed[metric] = [(v - lo) / (hi - lo) for v in vals]
        else:
            normed[metric] = [(hi - v) / (hi - lo) for v in vals]

    ranked: list[dict[str, Any]] = []
    for idx, cand in enumerate(eligible):
        score = sum(weights[m] * normed[m][idx] for m in weights)
        entry = dict(cand)
        entry["composite_score"] = round(score, 6)
        ranked.append(entry)

    ranked.sort(key=lambda c: (-c["composite_score"], c["name"]))
    return ranked


def pareto_frontier(candidates: Sequence[dict[str, Any]], *, x_metric: str, y_metric: str, x_higher: bool = True, y_higher: bool = False) -> list[str]:
    """Return names of non-dominated candidates (e.g., higher accuracy, lower latency/cost)."""
    front: list[str] = []
    for a in candidates:
        dominated = False
        for b in candidates:
            if a["name"] == b["name"]:
                continue
            better_x = b[x_metric] >= a[x_metric] if x_higher else b[x_metric] <= a[x_metric]
            better_y = b[y_metric] >= a[y_metric] if y_higher else b[y_metric] <= a[y_metric]
            strict = (
                (b[x_metric] > a[x_metric] if x_higher else b[x_metric] < a[x_metric])
                or (b[y_metric] > a[y_metric] if y_higher else b[y_metric] < a[y_metric])
            )
            if better_x and better_y and strict:
                dominated = True
                break
        if not dominated:
            front.append(a["name"])
    return front
