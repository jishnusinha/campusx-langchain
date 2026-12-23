"""Chapters 61-68: local spans, instrumentation, latency and thread grouping."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import langsmith as ls
from langchain_core.runnables import RunnableLambda
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from course.config import offline_trace, redact, turn_config
from course.handbook import retrieve


@dataclass(frozen=True)
class Span:
    name: str
    start_ms: int
    end_ms: int
    parent: str | None = None
    status: str = "ok"

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def wall_time_ms(spans: list[Span]) -> int:
    if not spans:
        return 0
    return max(span.end_ms for span in spans) - min(span.start_ms for span in spans)


def slowest(spans: list[Span]) -> Span:
    return max(spans, key=lambda span: span.duration_ms)


def overlap_warning(spans: list[Span]) -> bool:
    """True when child durations sum to more than the root wall clock."""
    roots = [span for span in spans if span.parent is None]
    children = [span for span in spans if span.parent is not None]
    if not roots or not children:
        return False
    return sum(span.duration_ms for span in children) > wall_time_ms(roots)


SCENARIOS = {
    "latency": [
        Span("parse_job", 0, 40),
        Span("compare_portfolio", 40, 90),
        Span("draft", 90, 860),
        Span("proofread", 860, 910),
    ],
    "cost_loop": [
        Span("research_agent", 0, 400, status="ok"),
        Span("tool_call", 10, 80, parent="research_agent"),
        Span("tool_call", 90, 160, parent="research_agent"),
        Span("tool_call", 170, 240, parent="research_agent"),
        Span("tool_call", 250, 320, parent="research_agent"),
    ],
    "quality": [
        Span("retrieve", 0, 30, status="ok"),
        Span("generate", 30, 120, status="ok"),
    ],
}


def diagnose(name: str) -> dict:
    spans = SCENARIOS[name]
    if name == "latency":
        culprit = slowest(spans)
        return {
            "symptom": "job assistance felt slow",
            "cause": culprit.name,
            "wall_ms": wall_time_ms(spans),
            "stage_ms": culprit.duration_ms,
        }
    if name == "cost_loop":
        calls = [span for span in spans if span.name == "tool_call"]
        return {
            "symptom": "research cost spike",
            "cause": "repeated tool calls",
            "tool_calls": len(calls),
            "budget": 2,
            "exhausted": len(calls) > 2,
        }
    evidence = retrieve("2026 India leave", "learner")
    answer_id = "hr-25"
    return {
        "symptom": "confident but stale handbook answer",
        "retrieved": [doc["id"] for doc in evidence],
        "cited": answer_id,
        "quality_failure": answer_id not in {doc["id"] for doc in evidence} or answer_id != "hr-26",
        "exception": False,
    }


@traceable(name="clean_text", run_type="chain")
def clean_text(text: str) -> str:
    return " ".join(text.split())


@traceable(name="summarize_fixture", run_type="chain")
def summarize_fixture(text: str) -> dict:
    cleaned = clean_text(text)
    return {"word_count": len(cleaned.split()), "text": cleaned}


@traceable(name="capture_local_run", run_type="chain")
def capture_local_run(text: str) -> dict:
    result = summarize_fixture(text)
    tree = get_current_run_tree()
    return {
        "result": result,
        "run_name": None if tree is None else tree.name,
        "has_run_id": tree is not None and tree.id is not None,
    }


def local_nested_trace(text: str) -> dict:
    """Run the nested functions with tracing kept local to this process."""
    with ls.tracing_context(enabled="local", project_name="campusx-local"):
        return capture_local_run(text)


def disabled_nested_trace(text: str) -> dict:
    with offline_trace():
        result = summarize_fixture(text)
        return {"result": result, "run_tree": get_current_run_tree()}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile needs at least one sample")
    if not 0 <= pct <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)


def estimate_cost(input_tokens: int, output_tokens: int, input_rate: float, output_rate: float) -> float:
    """Hypothetical tariff only. Rates are per token, supplied by the caller."""
    if min(input_tokens, output_tokens) < 0:
        raise ValueError("token counts cannot be negative")
    return input_tokens * input_rate + output_tokens * output_rate


class IndexCache:
    def __init__(self) -> None:
        self.builds = 0
        self.records: dict[str, list[dict]] = {}

    def key(self, content: str, splitter: str, model: str, role: str) -> str:
        import hashlib

        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return f"{digest}:{splitter}:{model}:{role}"

    def load(self, content: str, splitter: str, model: str, role: str) -> list[dict]:
        cache_key = self.key(content, splitter, model, role)
        if cache_key not in self.records:
            self.builds += 1
            self.records[cache_key] = retrieve(content, role) or [{"id": "none", "text": content}]
        return self.records[cache_key]


def job_chain() -> RunnableLambda:
    parse = RunnableLambda(lambda text: {"job": " ".join(text.split()), "skills": ["python"]})
    draft = RunnableLambda(lambda state: {**state, "draft": f"Apply with {', '.join(state['skills'])}."})
    return parse | draft


def run_job_chain(text: str) -> dict:
    started = time.perf_counter()
    with offline_trace():
        result = job_chain().invoke(text, config={"run_name": "job_assist", "tags": ["offline"]})
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {"result": result, "measured_ms": elapsed_ms}


def group_turns(principal: str, owned: dict[str, str], thread_id: str) -> dict:
    if owned.get(thread_id) != principal:
        raise PermissionError("thread is not owned by this user")
    return turn_config(thread_id, "v1")


def safe_stream_events(events: list[dict]) -> list[dict]:
    visible = []
    for event in events:
        kind = event.get("type")
        if kind == "token" and event.get("node") == "answer":
            visible.append({"type": "token", "text": event.get("text", "")})
        elif kind in {"tool_start", "tool_end", "error", "cancel"}:
            visible.append({"type": kind, "name": event.get("name", "tool")})
    return visible


def chat_trace_counts() -> dict:
    owned = {"thread-a": "user-1", "thread-b": "user-1"}
    turns = [
        ("user-1", "thread-a"),
        ("user-1", "thread-a"),
        ("user-1", "thread-b"),
    ]
    grouped: dict[str, int] = {}
    for principal, thread_id in turns:
        config = group_turns(principal, owned, thread_id)
        grouped[config["metadata"]["thread_id"]] = grouped.get(config["metadata"]["thread_id"], 0) + 1
    return grouped


def sanitized_metadata(raw: dict) -> dict:
    return redact(raw)
