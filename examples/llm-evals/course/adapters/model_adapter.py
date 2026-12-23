"""Shared request and estimated-cost controls for the optional examples."""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


JUDGE_MODEL = "gpt-4o-mini-2024-07-18"
MAX_PROMPT_BYTES = 16_000
MAX_COMPLETION_TOKENS = 1_024


class BudgetExhausted(RuntimeError):
    """The next request was refused before dispatch."""


def validate_usd(value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("A USD amount must be finite and nonnegative.")


@dataclass
class LiveBudgetGuard:
    """Request count and reserved USD estimates, not actual provider billing."""

    max_requests: int = 10
    max_usd: float = 0.50
    requests_used: int = 0
    usd_spent: float = 0.0
    _lock: Any = field(default_factory=Lock, init=False, repr=False, compare=False)

    @property
    def estimated_usd_reserved(self) -> float:
        return self.usd_spent  # Keep the original accumulator for existing callers.

    def check_and_record(self, estimated_usd: float) -> None:
        if os.getenv("LLM_EVALS_ALLOW_LIVE", "0") != "1":
            raise RuntimeError("Live model calls disabled; set LLM_EVALS_ALLOW_LIVE=1 to opt in.")
        validate_usd(self.max_usd)
        validate_usd(self.usd_spent)
        validate_usd(estimated_usd)
        if (type(self.max_requests) is not int or self.max_requests < 1
                or type(self.requests_used) is not int or self.requests_used < 0):
            raise ValueError("Request budget must be a positive integer and usage nonnegative.")
        with self._lock:
            if self.requests_used + 1 > self.max_requests:
                raise BudgetExhausted(f"Aborted: max_requests={self.max_requests} budget exhausted.")
            if self.usd_spent + estimated_usd > self.max_usd:
                raise BudgetExhausted(f"Aborted: max_usd=${self.max_usd:.4f} budget exhausted.")
            self.requests_used += 1
            self.usd_spent += estimated_usd


@dataclass(frozen=True)
class JudgePricing:
    """Caller-supplied USD per million input/output tokens for the pinned model."""

    input_usd_per_million: float
    output_usd_per_million: float

    def __post_init__(self) -> None:
        for value in (self.input_usd_per_million, self.output_usd_per_million):
            validate_usd(value)
            if value == 0:
                raise ValueError("Specify a positive provider rate for each token type.")

    def estimate_request(self, prompt_bytes: int) -> float:
        # Deliberately conservative proxy: one token per UTF-8 byte, 256 tokens for
        # a single chat message's framing, and the full output cap. It's not a quote.
        return ((prompt_bytes + 256) * self.input_usd_per_million
                + MAX_COMPLETION_TOKENS * self.output_usd_per_million) / 1_000_000


def _dry_generate(prompt: str, schema: Any = None) -> Any:
    raise RuntimeError("Dry SDK construction only; this judge cannot generate responses.")


class _MeteredJudge:
    def __init__(self, client: Any, budget: LiveBudgetGuard, pricing: JudgePricing):
        self.client = client
        self.budget = budget
        self.pricing = pricing

    def generate(self, prompt: str, schema: Any = None) -> Any:
        options = {}
        if schema is not None:
            definition = json.dumps(schema.model_json_schema())
            prompt = f"{prompt}\nReturn only a JSON object matching this schema:\n{definition}"
            options["response_format"] = {"type": "json_object"}
        prompt_bytes = len(prompt.encode("utf-8"))
        if prompt_bytes > MAX_PROMPT_BYTES:
            raise ValueError("Judge prompt exceeds the demonstration's input size cap.")
        self.budget.check_and_record(self.pricing.estimate_request(prompt_bytes))
        completion = self.client.chat.completions.create(
            model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_completion_tokens=MAX_COMPLETION_TOKENS, **options,
        )
        choice = completion.choices[0]
        content = choice.message.content
        if choice.finish_reason != "stop" or not content:
            raise ValueError("Judge returned no complete response.")
        return content if schema is None else schema.model_validate_json(content)


@contextmanager
def _live_openai_judge(budget: LiveBudgetGuard, pricing: JudgePricing):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError("Set OPENAI_API_KEY for the opt-in judge example.")
    from httpx import Client
    from openai import OpenAI

    with Client(timeout=20, trust_env=False, follow_redirects=False) as transport:
        with OpenAI(api_key=api_key, base_url="https://api.openai.com/v1",
                    http_client=transport, timeout=20, max_retries=0) as client:
            yield _MeteredJudge(client, budget, pricing).generate


def _metric_result(*, score: float, reason: str | None = None,
                   threshold: float | None = None) -> dict[str, Any]:
    if not math.isfinite(score) or not 0 <= score <= 1:
        return {"score": None, "reason": None, "status": "error", "error": "undefined_score"}
    status = "scored" if threshold is None else ("passed" if score >= threshold else "failed")
    return {"score": score, "reason": reason, "status": status, "error": None}


def _metric_error(error: Exception) -> dict[str, Any]:
    # SDK errors can include raw HTTP responses. Keep them out of example reports.
    return {"score": None, "reason": None, "status": "error", "error": type(error).__name__}
