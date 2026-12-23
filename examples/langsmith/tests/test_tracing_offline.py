import os

from course.config import force_offline, tracing_enabled_now, turn_config
from course.traces import (
    SCENARIOS,
    chat_trace_counts,
    diagnose,
    disabled_nested_trace,
    estimate_cost,
    local_nested_trace,
    overlap_warning,
    percentile,
    run_job_chain,
    safe_stream_events,
    sanitized_metadata,
    slowest,
    wall_time_ms,
)


def setup_function() -> None:
    force_offline()
    os.environ["LANGSMITH_DEMO_UPLOAD"] = "0"


def test_trace_disabled_by_default() -> None:
    assert tracing_enabled_now() is False
    payload = disabled_nested_trace("A synthetic   trace example.")
    assert payload["result"]["word_count"] == 4
    assert payload["run_tree"] is None


def test_local_nested_trace_does_not_need_upload() -> None:
    payload = local_nested_trace("A synthetic   trace example.")
    assert payload["result"]["text"] == "A synthetic trace example."
    assert payload["has_run_id"] is True


def test_latency_scenario_identifies_draft() -> None:
    spans = SCENARIOS["latency"]
    assert slowest(spans).name == "draft"
    assert wall_time_ms(spans) == 910
    assert diagnose("latency")["cause"] == "draft"


def test_parallel_children_are_not_wall_time() -> None:
    spans = [
        SCENARIOS["latency"][0].__class__("root", 0, 100),
        SCENARIOS["latency"][0].__class__("left", 0, 80, parent="root"),
        SCENARIOS["latency"][0].__class__("right", 0, 70, parent="root"),
    ]
    assert overlap_warning(spans) is True


def test_quality_failure_is_not_an_exception() -> None:
    result = diagnose("quality")
    assert result["quality_failure"] is True
    assert result["exception"] is False


def test_cost_loop_budget() -> None:
    result = diagnose("cost_loop")
    assert result["tool_calls"] == 4
    assert result["exhausted"] is True


def test_job_chain_and_cost_units() -> None:
    result = run_job_chain("  Python   role ")
    assert result["result"]["draft"] == "Apply with python."
    assert result["measured_ms"] >= 0
    assert estimate_cost(10, 5, 0.001, 0.002) == 0.02


def test_thread_grouping_and_redaction() -> None:
    assert chat_trace_counts() == {"thread-a": 2, "thread-b": 1}
    config = turn_config("opaque-thread-A", "v1")
    assert config["configurable"]["thread_id"] == config["metadata"]["thread_id"]
    cleaned = sanitized_metadata({"thread_id": "t1", "api_key": "abc", "email": "a@example.com"})
    assert cleaned["api_key"] == "[redacted]"
    assert cleaned["email"] == "[redacted]"


def test_stream_filter_and_percentile() -> None:
    visible = safe_stream_events(
        [
            {"type": "token", "node": "internal", "text": "scratch"},
            {"type": "token", "node": "answer", "text": "20 days"},
            {"type": "tool_start", "name": "calculator"},
            {"type": "state", "payload": {"secret": "no"}},
        ]
    )
    assert visible == [
        {"type": "token", "text": "20 days"},
        {"type": "tool_start", "name": "calculator"},
    ]
    assert percentile([1, 2, 3, 4, 100], 50) == 3
