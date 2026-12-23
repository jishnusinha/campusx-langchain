"""Offline LangSmith evaluation and explicit synthetic dataset/trace publishing."""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from random import random
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from ..fixtures import CANARY_TOKEN
from ._public_fixtures import PUBLIC_CASE_IDS, public_case
from .model_adapter import LiveBudgetGuard, validate_usd


_API_URL = "https://api.smith.langchain.com"
_PROJECT = "campusx-public-synthetic-evals"
_ANSWER_PRESENT = "public_demo_answer_present_v1"
_EXACT_MATCH = "public_demo_exact_match_v1"


def sanitize_trace_for_upload(trace: dict[str, Any]) -> dict[str, Any]:
    """Project metadata for local teaching; not authorization for external upload."""
    if trace.get("pii_flagged"):
        raise PermissionError("Refusing to export PII-flagged trace to external service")
    serialized = str(trace)
    if CANARY_TOKEN in serialized or "eng-private" in trace.get("context_ids", []):
        raise PermissionError("Refusing to export restricted engineering context or canary token")
    return {
        "run_id": trace["run_id"],
        "thread_id": trace.get("thread_id"),
        "app_version": trace.get("app_version"),
        "role": trace.get("role"),
        "context_ids": list(trace.get("context_ids", [])),
        "latency_ms": trace.get("latency_ms"),
        "status": trace.get("status"),
    }


def upload_enabled() -> bool:
    return (
        os.getenv("LLM_EVALS_ALLOW_LIVE", "0") == "1"
        and os.getenv("LANGSMITH_DEMO_UPLOAD") == "1"
        and os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    )


def _toy_target(inputs: dict) -> dict[str, str]:
    # A fixture replay, not an LLM. No reference is passed as target input.
    for fixture_id in PUBLIC_CASE_IDS:
        case = public_case(fixture_id)
        if inputs == {"question": case.question}:
            return {"answer": case.response}
    raise PermissionError("Unknown public target input.")


def _answer_present(outputs: dict) -> dict:
    return {"key": _ANSWER_PRESENT, "score": int(bool(outputs.get("answer", "").strip()))}


def _exact_match(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": _EXACT_MATCH, "score": int(outputs.get("answer") == reference_outputs["answer"])}


@contextmanager
def _smith_client(budget: LiveBudgetGuard | None = None, estimated_usd: float = 0):
    from langsmith import Client
    from requests import Session
    from urllib3.util.retry import Retry

    class CourseSession(Session):
        def send(self, request, **kwargs):
            if budget is None:
                raise RuntimeError("The LangSmith dry run cannot use HTTP.")
            if not upload_enabled():
                raise RuntimeError("LangSmith upload has not been enabled.")
            url = urlsplit(request.url)
            if (url.scheme, url.netloc) != ("https", "api.smith.langchain.com"):
                raise PermissionError("Only the configured LangSmith API origin is permitted.")
            budget.check_and_record(estimated_usd)
            kwargs["allow_redirects"] = False
            response = super().send(request, **kwargs)
            if 300 <= response.status_code < 400:
                response.close()
                raise RuntimeError("LangSmith redirects are disabled for this demo.")
            return response

    class CourseClient(Client):
        def request_with_retries(self, *args, **kwargs):
            # Some SDK operations retry independently from urllib3.
            kwargs["stop_after_attempt"] = 1
            return super().request_with_retries(*args, **kwargs)

    with CourseSession() as session:
        session.trust_env = False
        yield CourseClient(
            api_url=_API_URL if budget is not None else "http://localhost:1984",
            api_key=os.getenv("LANGSMITH_API_KEY") if budget is not None else "",
            api_urls={},
            session=session, retry_config=Retry(total=0), timeout_ms=10_000,
            auto_batch_tracing=False, tracing_mode="langsmith", tracing_sampling_rate=1.0,
            omit_traced_runtime_info=True,
        )


def run_public_langsmith(fixture_id: str) -> dict[str, int]:
    """Run the pinned evaluate API locally with one in-memory Example and no uploads."""
    case = public_case(fixture_id)
    from langsmith import tracing_context
    from langsmith.schemas import Example

    example = Example(id=uuid4(), inputs={"question": case.question}, outputs={"answer": case.reference})
    with _smith_client() as client, tracing_context(enabled=False, client=client):
        results = client.evaluate(
            _toy_target, data=[example], evaluators=[_exact_match, _answer_present],
            upload_results=False, disable_evaluator_tracing=True,
            max_concurrency=0, num_repetitions=1,
        )
        row, = results
    return {entry.key: int(entry.score) for entry in row["evaluation_results"]["results"]}


def _require_upload(estimated_usd_per_request: float) -> None:
    validate_usd(estimated_usd_per_request)
    if not upload_enabled():
        raise RuntimeError(
            "Set LLM_EVALS_ALLOW_LIVE=1, LANGSMITH_DEMO_UPLOAD=1, "
            "LANGSMITH_TRACING=true and LANGSMITH_API_KEY for public fixture uploads."
        )


def publish_public_langsmith_dataset(fixture_id: str, *, budget: LiveBudgetGuard,
                                     estimated_usd_per_request: float) -> dict[str, str]:
    """Create one synthetic dataset row. Caller estimates service charges; quota still applies.

    Each invocation creates a new dataset. SDK housekeeping reads also use the request budget.
    An interrupted upload may leave a partially populated dataset in the workspace.
    """
    case = public_case(fixture_id)
    _require_upload(estimated_usd_per_request)
    name = f"campusx-public-synthetic-{uuid4().hex[:12]}"
    with _smith_client(budget, estimated_usd_per_request) as client:
        # Override the default runtime metadata attached by Client.create_dataset.
        dataset = client.create_dataset(name, metadata={"runtime": {}, "synthetic": True})
        example = client.create_example(
            dataset_id=dataset.id, inputs={"question": case.question},
            reference_outputs={"answer": case.reference}, metadata={"synthetic": True},
        )
    return {"dataset_id": str(dataset.id), "dataset_name": name, "example_id": str(example.id)}


def publish_public_langsmith_trace(fixture_id: str, *, budget: LiveBudgetGuard,
                                   estimated_usd_per_request: float,
                                   sample_rate: float = 0.1) -> dict[str, Any]:
    """Sample one synthetic run and attach the same reference-free score used offline.

    This demonstrates client-side sampling and feedback, not configuring a hosted online
    evaluator. Hosted rules have their own sampling and filters; use the synthetic tag.
    """
    case = public_case(fixture_id)
    validate_usd(sample_rate)
    if sample_rate > 1:
        raise ValueError("sample_rate must be between zero and one.")
    _require_upload(estimated_usd_per_request)
    if random() >= sample_rate:
        return {"status": "skipped_sample", "sample_rate": sample_rate}
    run_id = uuid4()
    now = datetime.now(timezone.utc)
    inputs = {"question": case.question}
    outputs = _toy_target(inputs)
    feedback = _answer_present(outputs)
    with _smith_client(budget, estimated_usd_per_request) as client:
        client.create_run(
            "public-toy-answer", inputs, "chain", id=run_id, trace_id=run_id,
            project_name=_PROJECT, outputs=outputs, start_time=now, end_time=now,
            tags=["campusx-public-synthetic"],
            extra={"metadata": {"synthetic": True, "sample_rate": sample_rate}},
        )
        client.create_feedback(run_id=run_id, trace_id=run_id, **feedback)
    return {"status": "uploaded", "run_id": str(run_id), "sample_rate": sample_rate, **feedback}
