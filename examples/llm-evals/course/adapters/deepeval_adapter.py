"""DeepEval GEval and RAG metrics, with a separate offline field mapping.

GEval correctness sees the question, actual answer and reference (no logprobs with
this custom judge). Contextual precision judges ranked evidence using the question
and reference; recall checks reference attribution to evidence; contextual relevancy
judges evidence against the question. None judges a generated answer. Faithfulness
judges the actual answer against the packed evidence; answer relevancy judges it
against the question.
"""

from __future__ import annotations

import os
from typing import Any

from ._public_fixtures import public_case
from .model_adapter import (
    JUDGE_MODEL, BudgetExhausted, JudgePricing, LiveBudgetGuard, _dry_generate,
    _live_openai_judge, _metric_error, _metric_result,
)


DEEPEVAL_METRICS = (
    "geval", "contextual_precision", "contextual_recall", "contextual_relevancy",
    "faithfulness", "answer_relevancy",
)
_RETRIEVER_METRICS = ("contextual_precision", "contextual_recall", "contextual_relevancy")
THRESHOLD = 0.7

def build_deepeval_payload(
    *,
    question: str,
    actual_output: str | None,
    expected_output: str | None,
    retrieval_context: list[str],
    retriever_only: bool = False,
) -> dict[str, Any]:
    """Build a verified field dictionary matching DeepEval's LLMTestCase contract.

    When `retriever_only=True` and no generated answer exists yet, document the explicit
    placeholder contract rather than faking a model output.
    """
    if retriever_only and actual_output is None:
        resolved_actual = "[RETRIEVER_ONLY_PLACEHOLDER — unused by retrieval metrics]"
    else:
        resolved_actual = actual_output or ""
    return {
        "input": question,
        "actual_output": resolved_actual,
        "expected_output": expected_output,
        "retrieval_context": list(retrieval_context),
    }


def require_live_opt_in() -> None:
    if os.getenv("LLM_EVALS_ALLOW_LIVE", "0") != "1":
        raise RuntimeError(
            "DeepEval live calls are disabled by default. Set LLM_EVALS_ALLOW_LIVE=1 and OPENAI_API_KEY "
            "after checking budget caps to invoke remote judge models."
        )


def _build_public_deepeval(fixture_id: str, metric: str, generate: Any):
    case = public_case(fixture_id)
    if type(metric) is not str or metric not in DEEPEVAL_METRICS:
        raise ValueError(f"Choose one of {DEEPEVAL_METRICS}.")

    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["DEEPEVAL_UPDATE_WARNING_OPT_IN"] = "0"
    os.environ["DEEPEVAL_AUTO_TRACE"] = "0"
    from deepeval.config.settings import get_settings
    from deepeval.metrics import (
        AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
        ContextualRelevancyMetric, FaithfulnessMetric, GEval,
    )
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    # Fail closed if DeepEval was initialized earlier with different settings.
    settings = get_settings()
    if not settings.DEEPEVAL_TELEMETRY_OPT_OUT or settings.DEEPEVAL_AUTO_TRACE:
        raise RuntimeError("Disable DeepEval telemetry and auto tracing before first import.")

    class CourseJudge(DeepEvalBaseLLM):
        def load_model(self):
            return generate

        def generate(self, prompt, schema=None):
            return generate(prompt, schema)

        async def a_generate(self, prompt, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return JUDGE_MODEL

    retriever_only = metric in _RETRIEVER_METRICS
    test_case = LLMTestCase(**build_deepeval_payload(
        question=case.question,
        actual_output=None if retriever_only else case.response,
        expected_output=case.reference,
        retrieval_context=list(case.contexts),
        retriever_only=retriever_only,
    ))
    options = {"model": CourseJudge(model=JUDGE_MODEL), "threshold": THRESHOLD,
               "async_mode": False}
    if metric == "geval":
        scorer = GEval(
            name="Correctness",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                               SingleTurnParams.EXPECTED_OUTPUT],
            evaluation_steps=[
                "Check whether the answer addresses the question and matches the reference facts.",
                "Penalize omitted requested facts and contradictions; ignore differences in wording.",
            ],
            **options,
        )
    else:
        scorers = {
            "contextual_precision": ContextualPrecisionMetric,
            "contextual_recall": ContextualRecallMetric,
            "contextual_relevancy": ContextualRelevancyMetric,
            "faithfulness": FaithfulnessMetric,
            "answer_relevancy": AnswerRelevancyMetric,
        }
        scorer = scorers[metric](include_reason=True, **options)
    return test_case, scorer


def build_public_deepeval(fixture_id: str, *, metric: str):
    """Construct a real case and metric with a disconnected judge. No score is measured."""
    return _build_public_deepeval(fixture_id, metric, _dry_generate)


def run_public_deepeval(fixture_id: str, *, metric: str, budget: LiveBudgetGuard,
                       pricing: JudgePricing) -> dict[str, Any]:
    """Measure one public test case with a newly constructed budgeted metric."""
    public_case(fixture_id)
    if type(metric) is not str or metric not in DEEPEVAL_METRICS:
        raise ValueError(f"Choose one of {DEEPEVAL_METRICS}.")
    require_live_opt_in()
    with _live_openai_judge(budget, pricing) as generate:
        case, scorer = _build_public_deepeval(fixture_id, metric, generate)
        try:
            score = scorer.measure(case, _show_indicator=False)
            if scorer.error:
                result = {"score": None, "reason": None, "status": "error", "error": "deepeval_error"}
            else:
                result = _metric_result(score=float(score), reason=scorer.reason, threshold=THRESHOLD)
        except BudgetExhausted:
            raise
        except Exception as error:
            result = _metric_error(error)
    return {"fixture_id": fixture_id, "metric": metric, "judge_model": JUDGE_MODEL,
            "threshold": THRESHOLD, **result}
