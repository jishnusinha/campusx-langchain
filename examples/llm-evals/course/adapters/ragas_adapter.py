"""Ragas SingleTurnSample mapping and opt-in v0.4 metrics collections example."""

from __future__ import annotations

import os
from typing import Any

from ._public_fixtures import public_case
from .model_adapter import (
    JUDGE_MODEL, BudgetExhausted, JudgePricing, LiveBudgetGuard, _dry_generate,
    _live_openai_judge, _metric_error, _metric_result,
)


RAGAS_METRICS = ("faithfulness", "context_recall")

def build_ragas_sample_payload(
    *,
    question: str,
    response: str,
    retrieved_contexts: list[str],
    reference: str | None = None,
) -> dict[str, Any]:
    """Map case/output fields to SingleTurnSample keys; no SDK or network needed."""
    payload: dict[str, Any] = {
        "user_input": question,
        "response": response,
        "retrieved_contexts": list(retrieved_contexts),
    }
    if reference is not None:
        payload["reference"] = reference
    return payload


def require_live_opt_in() -> None:
    if os.getenv("LLM_EVALS_ALLOW_LIVE", "0") != "1":
        raise RuntimeError(
            "Ragas live evaluation is disabled by default. Set LLM_EVALS_ALLOW_LIVE=1 to opt in."
        )


def _build_public_ragas(fixture_id: str, metric: str, generate: Any):
    case = public_case(fixture_id)
    if type(metric) is not str or metric not in RAGAS_METRICS:
        raise ValueError(f"Choose one of {RAGAS_METRICS}.")

    # Disable optional Ragas usage tracking before loading the SDK.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from ragas import SingleTurnSample
    from ragas._analytics import do_not_track
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import ContextRecall, Faithfulness

    if not do_not_track():
        raise RuntimeError("Disable Ragas usage tracking before first import in this process.")

    class CourseJudge(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model):
            return generate(prompt, response_model)

        async def agenerate(self, prompt, response_model):
            # The example is serial and uses the same bounded call path as DeepEval.
            return self.generate(prompt, response_model)

    sample = SingleTurnSample(**build_ragas_sample_payload(
        question=case.question, response=case.response, reference=case.reference,
        retrieved_contexts=list(case.contexts),
    ))
    judge = CourseJudge()
    if metric == "faithfulness":
        return sample, Faithfulness(llm=judge)
    return sample, ContextRecall(llm=judge)


def build_public_ragas(fixture_id: str, *, metric: str):
    """Construct a real sample and modern metric with a disconnected judge."""
    return _build_public_ragas(fixture_id, metric, _dry_generate)


def run_public_ragas(fixture_id: str, *, metric: str, budget: LiveBudgetGuard,
                     pricing: JudgePricing) -> dict[str, Any]:
    """Score one public example; every judge request consumes the shared budget."""
    public_case(fixture_id)
    if type(metric) is not str or metric not in RAGAS_METRICS:
        raise ValueError(f"Choose one of {RAGAS_METRICS}.")
    require_live_opt_in()
    with _live_openai_judge(budget, pricing) as generate:
        sample, scorer = _build_public_ragas(fixture_id, metric, generate)
        # Collections metrics use named inputs (not legacy single_turn_score).
        # Faithfulness uses the actual response; recall uses reference attribution.
        inputs = {"user_input": sample.user_input, "retrieved_contexts": sample.retrieved_contexts}
        if metric == "faithfulness":
            inputs["response"] = sample.response
        else:
            inputs["reference"] = sample.reference
        try:
            result = _metric_result(score=float(scorer.score(**inputs).value))
        except BudgetExhausted:
            raise
        except Exception as error:
            result = _metric_error(error)
    return {"fixture_id": fixture_id, "metric": metric, "judge_model": JUDGE_MODEL, **result}
