"""Latency percentiles, TTFT/TPOT, token economics, and reliability budgets (Ch. 103–104)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import ceil, isfinite
from statistics import mean
from sys import float_info
from threading import Lock
from time import perf_counter, sleep
from typing import Any, Callable, Iterable, Sequence


_REQUEST_STATUSES = frozenset({"ok", "timeout", "error", "schema_error", "rate_limited", "budget_skipped"})


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and abs(value) <= float_info.max and isfinite(value)


def percentile_nearest_rank(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile for 0 < p <= 100. Explicitly documented method."""
    if not values or not _finite(p) or not (0 < p <= 100):
        raise ValueError("Need non-empty samples and 0 < p <= 100")
    if any(not _finite(value) or value < 0 for value in values):
        raise ValueError("Latency samples must be finite and nonnegative")
    ordered = sorted(values)
    idx = max(1, ceil((p / 100.0) * len(ordered))) - 1
    return float(ordered[idx])


def summarize_latencies(
    latencies_s: Sequence[float],
    *,
    warmup_count: int = 0,
    timeout_count: int = 0,
) -> dict[str, Any]:
    """Summarize warm latency percentiles without silently hiding cold starts or timeouts."""
    if type(warmup_count) is not int or not 0 <= warmup_count < len(latencies_s):
        raise ValueError("warmup_count must leave at least one warm sample")
    if type(timeout_count) is not int or timeout_count < 0:
        raise ValueError("timeout_count must be a nonnegative integer")
    if any(not _finite(value) or value < 0 for value in latencies_s):
        raise ValueError("Latency samples must be finite and nonnegative")
    warm = list(latencies_s[warmup_count:])
    return {
        "n_warm": len(warm),
        "n_warmup_excluded": warmup_count,
        "n_timeouts": timeout_count,
        "cold_samples_s": list(latencies_s[:warmup_count]),
        "mean_s": mean(warm),
        "p50_s": percentile_nearest_rank(warm, 50),
        "p95_s": percentile_nearest_rank(warm, 95),
        "p99_s": percentile_nearest_rank(warm, 99),
        "method": "nearest_rank",
    }


def measure_stage_timings(
    stages: Sequence[tuple[str, Callable[[], Any]]], *, clock: Callable[[], float] = perf_counter,
) -> dict[str, Any]:
    """Measure sequential pipeline stages using monotonic perf_counter."""
    names = [name for name, _ in stages]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Stage names must be non-empty and unique")
    timings_ms: dict[str, float] = {}
    t_total_0 = clock()
    outputs: dict[str, Any] = {}
    for name, fn in stages:
        t0 = clock()
        outputs[name] = fn()
        timings_ms[name] = round((clock() - t0) * 1000.0, 3)
    total_ms = round((clock() - t_total_0) * 1000.0, 3)
    return {"timings_ms": timings_ms, "total_ms": total_ms, "outputs": outputs}


def compute_streaming_metrics(
    token_timestamps_s: Sequence[float], start_s: float, *, end_s: float | None = None,
) -> dict[str, float | None]:
    """Compute TTFT, elapsed time, and mean inter-token time (undefined with fewer than two tokens)."""
    last = start_s
    if not _finite(start_s):
        raise ValueError("Stream start must be finite")
    for timestamp in token_timestamps_s:
        if not _finite(timestamp) or timestamp < last or not _finite(timestamp - start_s):
            raise ValueError("Token arrival times must be finite and monotonic")
        last = timestamp
    if end_s is not None and (not _finite(end_s) or end_s < last or not _finite(end_s - start_s)):
        raise ValueError("Stream end must be finite and at or after the final arrival")
    if not token_timestamps_s:
        return {"ttft_s": None, "total_s": None if end_s is None else end_s - start_s, "tpot_s": None}
    ttft = token_timestamps_s[0] - start_s
    total = (last if end_s is None else end_s) - start_s
    tpot = (last - token_timestamps_s[0]) / (len(token_timestamps_s) - 1) if len(token_timestamps_s) > 1 else None
    return {"ttft_s": ttft, "total_s": total, "tpot_s": tpot}


def measure_stream_timing(
    start_stream: Callable[[], Iterable[Any]], *, max_tokens: int = 256, timeout_s: float = 1.0,
    clock: Callable[[], float] = perf_counter,
) -> dict[str, Any]:
    """Measure a trusted local stream. Iteration must be bounded and cooperative.

    The cap stops consumption without probing for an extra token; reaching it reports
    `token_limit`, since stream completion is then unknown. The deadline is checked
    between chunks and cannot pre-empt a blocking iterator. Yield one token per chunk
    if reporting token-level rather than chunk-level timing.
    """
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("max_tokens must be in [1, 4096]")
    if not _finite(timeout_s) or not 0 < timeout_s <= 10:
        raise ValueError("timeout_s must be in (0, 10]")
    start = end = clock()
    deadline = start + timeout_s
    timestamps: list[float] = []
    stream = iter(start_stream())
    status = "token_limit"
    try:
        while len(timestamps) < max_tokens:
            if (end := clock()) >= deadline:
                status = "timeout"
                break
            try:
                next(stream)
            except StopIteration:
                end = clock()
                status = "timeout" if end >= deadline else "ok"
                break
            end = clock()
            if end >= deadline:
                status = "timeout"
                break
            timestamps.append(end)
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    return {"status": status, "n_tokens": len(timestamps), **compute_streaming_metrics(timestamps, start, end_s=end)}


def token_cost(
    input_tokens: int,
    output_tokens: int,
    input_per_m: float,
    output_per_m: float,
    *,
    cached_input_tokens: int = 0,
    cached_input_per_m: float | None = None,
) -> float:
    """Compute per-request cost separating billable cached prefix tokens from uncached input tokens.

    Validates `0 <= cached_input_tokens <= input_tokens` so cached tokens are never double-counted.
    All prices passed in teaching examples are illustrative unless pinned to a verified pricing date.
    """
    if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens, cached_input_tokens)):
        raise ValueError("Token counts must be nonnegative integers")
    if cached_input_tokens > input_tokens:
        raise ValueError("cached_input_tokens cannot exceed total input_tokens")
    uncached_in = input_tokens - cached_input_tokens
    cached_rate = input_per_m if cached_input_per_m is None else cached_input_per_m
    if any(not _finite(rate) or rate < 0 for rate in (input_per_m, output_per_m, cached_rate)):
        raise ValueError("Token rates must be finite and nonnegative")
    return (
        uncached_in * input_per_m
        + cached_input_tokens * cached_rate
        + output_tokens * output_per_m
    ) / 1_000_000.0


def reliability_summary(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute request-level success, failure, timeout, schema-error, and retry-request rates."""
    if not events:
        raise ValueError("Reliability event list cannot be empty")
    for event in events:
        status = event.get("final_status")
        attempts = event.get("attempts", 1)
        if (not isinstance(status, str) or status not in _REQUEST_STATUSES or type(attempts) is not int
                or attempts < 0 or (attempts == 0 and status not in {"budget_skipped", "timeout"})
                or (attempts > 0 and status == "budget_skipped")):
            raise ValueError("Invalid request status or attempt count")
    n = len(events)
    success = sum(1 for e in events if e["final_status"] == "ok")
    timeouts = sum(1 for e in events if e["final_status"] == "timeout")
    schema_errors = sum(1 for e in events if e["final_status"] == "schema_error")
    retried = sum(1 for e in events if e.get("attempts", 1) > 1)
    total_attempts = sum(e.get("attempts", 1) for e in events)
    return {
        "n_requests": n,
        "total_attempts": total_attempts,
        "success_rate": success / n,
        "failure_rate": (n - success) / n,
        "timeout_rate": timeouts / n,
        "schema_error_rate": schema_errors / n,
        "retry_request_rate": retried / n,
        "n_budget_skipped": sum(e["final_status"] == "budget_skipped" for e in events),
    }


def run_local_load(
    request_fn: Callable[[int, float], str], *, requests: int = 20, concurrency: int = 4,
    max_attempts_per_s: float = 20, request_timeout_s: float = 0.5, max_retries: int = 1,
    run_timeout_s: float = 5, warmup_count: int = 0,
) -> dict[str, Any]:
    """Run a bounded closed-loop teaching load against a trusted local function.

    `request_fn(request_id, remaining_s)` must honor its cooperative deadline and
    return a request status. The rate cap applies to attempts including retries.
    Only timeout/rate-limit results are retried; warmup runs before measurement.
    """
    for name, value, lower, upper in (
        ("requests", requests, 1, 200), ("concurrency", concurrency, 1, 16),
        ("warmup_count", warmup_count, 0, 20), ("max_retries", max_retries, 0, 3),
    ):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    for name, value, upper in (
        ("max_attempts_per_s", max_attempts_per_s, 1000), ("request_timeout_s", request_timeout_s, 5),
        ("run_timeout_s", run_timeout_s, 20),
    ):
        if not _finite(value) or not 0 < value <= upper:
            raise ValueError(f"{name} must be in (0, {upper}]")

    pace_lock, schedule_lock = Lock(), Lock()
    next_attempt = perf_counter()
    run_deadline = next_attempt + run_timeout_s

    def admit_attempt(deadline: float) -> bool:
        nonlocal next_attempt
        while True:
            with pace_lock:
                now = perf_counter()
                if max(now, next_attempt) >= deadline:
                    return False
                wait = next_attempt - now
                if wait <= 0:
                    next_attempt = now + 1 / max_attempts_per_s
                    return True
            sleep(wait)

    def run_request(request_id: int) -> dict[str, Any]:
        start = perf_counter()
        deadline = min(start + request_timeout_s, run_deadline)
        attempts = 0
        status = "budget_skipped" if start >= run_deadline else "timeout"
        while attempts <= max_retries and admit_attempt(deadline):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                status = "timeout"
                break
            attempts += 1
            try:
                status = request_fn(request_id, remaining)
            except TimeoutError:
                status = "timeout"
            except Exception:
                status = "error"
            if perf_counter() >= deadline:
                status = "timeout"
                break
            if not isinstance(status, str) or status not in _REQUEST_STATUSES - {"budget_skipped"}:
                status = "schema_error"
            if status not in {"timeout", "rate_limited"}:
                break
        return {"request_id": request_id, "final_status": status, "attempts": attempts,
                "elapsed_s": perf_counter() - start}

    warmup = [run_request(request_id) for request_id in range(warmup_count)]
    start = perf_counter()
    pending = iter(range(warmup_count, warmup_count + requests))

    def worker() -> list[dict[str, Any]]:
        rows = []
        while True:
            with schedule_lock:
                request_id = next(pending, None)
            if request_id is None:
                return rows
            rows.append(run_request(request_id))

    with ThreadPoolExecutor(max_workers=min(concurrency, requests)) as executor:
        groups = [executor.submit(worker) for _ in range(min(concurrency, requests))]
        events = sorted((row for future in groups for row in future.result()), key=lambda e: e["request_id"])
    elapsed = perf_counter() - start
    outcome = reliability_summary(events)
    completed = [row["elapsed_s"] for row in events if row["final_status"] == "ok"]
    return {
        "mode": "local_closed_loop", "events": events, "warmup": warmup, "elapsed_s": elapsed,
        "reliability": outcome, "successes_per_s": len(completed) / elapsed if elapsed > 0 else None,
        "successful_latency": summarize_latencies(completed) if completed else None,
    }
