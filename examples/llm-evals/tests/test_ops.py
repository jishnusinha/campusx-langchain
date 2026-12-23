"""Latency percentiles, TTFT/TPOT, token cost, and reliability budget tests (Ch. 103–104)."""

from threading import Barrier, Lock

import pytest

from course.ops import (
    compute_streaming_metrics,
    measure_stage_timings,
    measure_stream_timing,
    percentile_nearest_rank,
    reliability_summary,
    run_local_load,
    summarize_latencies,
    token_cost,
)


def test_percentiles_streaming_and_stage_timings():
    sample = [1, 2, 2, 3, 10]
    assert percentile_nearest_rank(sample, 50) == 2.0
    assert percentile_nearest_rank(sample, 95) == 10.0
    assert percentile_nearest_rank(sample, 99) == 10.0
    summary = summarize_latencies([9.5, 1.0, 2.0, 2.0, 3.0, 10.0], warmup_count=1, timeout_count=1)
    assert summary["n_warm"] == 5 and summary["p50_s"] == 2.0 and summary["n_timeouts"] == 1

    stream = compute_streaming_metrics([10.6, 11.2, 11.8, 13.0], start_s=10.0)
    assert abs(stream["ttft_s"] - 0.6) < 1e-9
    assert abs(stream["total_s"] - 3.0) < 1e-9

    st = measure_stage_timings([("retrieve", lambda: ["hr-26"]), ("generate", lambda: "20 days")])
    assert "retrieve" in st["timings_ms"] and st["total_ms"] >= 0.0


def test_token_cost_and_reliability_dry_runs():
    cost = token_cost(400, 100, 2.0, 8.0)
    assert abs(cost - 0.0016) < 1e-12
    assert abs(cost * 50_000 * 30 - 2400.0) < 1e-8

    # Cached prefix discount without double-counting
    cached_cost = token_cost(400, 100, 2.0, 8.0, cached_input_tokens=300, cached_input_per_m=0.5)
    assert cached_cost < cost
    with pytest.raises(ValueError):
        token_cost(100, 50, 2.0, 8.0, cached_input_tokens=150)

    events = (
        [{"final_status": "ok", "attempts": 1}] * 12
        + [{"final_status": "ok", "attempts": 2}] * 5
        + [{"final_status": "timeout", "attempts": 1}] * 2
        + [{"final_status": "schema_error", "attempts": 1}] * 1
    )
    rel = reliability_summary(events)
    assert rel["n_requests"] == 20
    assert abs(rel["success_rate"] - 0.85) < 1e-12
    assert abs(rel["failure_rate"] - 0.15) < 1e-12
    assert abs(rel["retry_request_rate"] - 0.25) < 1e-12


def test_stream_instrumentation_with_fake_clock_and_completion():
    now = [10.0]

    def stream():
        now[0] += 0.25
        yield "one"
        now[0] += 0.5
        yield "two"
        now[0] += 0.25

    metrics = measure_stream_timing(stream, clock=lambda: now[0], timeout_s=2)
    assert metrics == {"status": "ok", "n_tokens": 2, "ttft_s": 0.25, "total_s": 1.0, "tpot_s": 0.5}
    limited = measure_stream_timing(stream, clock=lambda: now[0], max_tokens=1)
    assert limited == {"status": "token_limit", "n_tokens": 1, "ttft_s": 0.25, "total_s": 0.25, "tpot_s": None}
    timed_out = measure_stream_timing(stream, clock=lambda: now[0], timeout_s=0.5)
    assert timed_out["status"] == "timeout" and timed_out["n_tokens"] == 1
    with pytest.raises(ValueError, match="monotonic"):
        compute_streaming_metrics([2.0, 1.0], 0.0)
    with pytest.raises(ValueError, match="finite"):
        summarize_latencies([float("nan"), 1.0])


def test_local_load_keeps_warmup_and_retries_separate():
    calls = []

    def local_request(request_id, remaining_s):
        assert remaining_s > 0
        calls.append(request_id)
        if request_id == 1 and calls.count(1) == 1:
            return "rate_limited"
        return "ok" if request_id < 2 else "schema_error"

    run = run_local_load(
        local_request, requests=2, concurrency=1, warmup_count=1,
        max_attempts_per_s=1000, request_timeout_s=1, max_retries=1,
    )
    assert calls == [0, 1, 1, 2]
    assert run["reliability"]["total_attempts"] == 3
    assert run["reliability"]["retry_request_rate"] == 0.5
    assert run["reliability"]["schema_error_rate"] == 0.5
    assert run["successful_latency"]["n_warm"] == 1
    with pytest.raises(ValueError, match="concurrency"):
        run_local_load(local_request, concurrency=17)


def test_local_load_rate_pacing_does_not_start_attempt_past_deadline():
    calls = []

    def local_request(request_id, remaining_s):
        calls.append((request_id, remaining_s))
        return "ok"

    run = run_local_load(
        local_request, requests=2, concurrency=1, warmup_count=1,
        max_attempts_per_s=0.1, request_timeout_s=0.2,
    )
    assert len(calls) == 1
    assert run["reliability"]["timeout_rate"] == 1
    assert run["successful_latency"] is None


def test_local_load_uses_at_most_the_configured_concurrency():
    barrier = Barrier(2)
    lock = Lock()
    active = peak = 0

    def local_request(request_id, remaining_s):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if request_id < 2:
                barrier.wait(timeout=remaining_s)
            return "ok"
        finally:
            with lock:
                active -= 1

    run = run_local_load(local_request, requests=6, concurrency=2, max_attempts_per_s=1000,
                         request_timeout_s=2, max_retries=0)
    assert peak == 2
    assert run["reliability"]["success_rate"] == 1.0
    assert [row["request_id"] for row in run["events"]] == list(range(6))
