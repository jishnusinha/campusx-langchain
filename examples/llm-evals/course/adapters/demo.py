"""Optional SDK lab. Default mode neither calls a judge nor uploads anything."""

import argparse
import json

from ._public_fixtures import PUBLIC_CASE_IDS
from .deepeval_adapter import DEEPEVAL_METRICS, build_public_deepeval, run_public_deepeval
from .langsmith_adapter import run_public_langsmith
from .model_adapter import BudgetExhausted, JudgePricing, LiveBudgetGuard
from .ragas_adapter import RAGAS_METRICS, build_public_ragas, run_public_ragas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", choices=("deepeval", "ragas", "langsmith"))
    parser.add_argument("--fixture", choices=PUBLIC_CASE_IDS, default="incorrect")
    parser.add_argument("--metric")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    args = parser.parse_args(argv)
    sdk, fixture, mode = args.sdk, args.fixture, args.mode

    if sdk == "langsmith":
        if mode == "live" or args.metric:
            parser.error("LangSmith here is local only and runs two deterministic evaluators.")
        result = {"status": "scored", "scores": run_public_langsmith(fixture)}
    else:
        if sdk == "deepeval":
            build, run, metrics = build_public_deepeval, run_public_deepeval, DEEPEVAL_METRICS
        else:
            build, run, metrics = build_public_ragas, run_public_ragas, RAGAS_METRICS
        metric = args.metric or metrics[0]
        if metric not in metrics:
            parser.error(f"{sdk} metric must be one of {', '.join(metrics)}.")
        if mode == "offline":
            case, scorer = build(fixture, metric=metric)
            result = {
                "status": "constructed", "score": None, "metric": metric,
                "case_class": type(case).__name__, "metric_class": type(scorer).__name__,
            }
        else:
            if any(value is None for value in (args.max_requests, args.max_usd,
                                                args.input_usd_per_million, args.output_usd_per_million)):
                parser.error("Live mode requires --max-requests, --max-usd and both token rates.")
            if args.max_requests < 1:
                parser.error("--max-requests must be positive.")
            try:
                pricing = JudgePricing(args.input_usd_per_million, args.output_usd_per_million)
                budget = LiveBudgetGuard(max_requests=args.max_requests, max_usd=args.max_usd)
                result = run(fixture, metric=metric, budget=budget, pricing=pricing)
            except (BudgetExhausted, ValueError, RuntimeError) as error:
                parser.exit(2, f"{type(error).__name__}: {error}\n")
            result["requests_used"] = budget.requests_used
            result["estimated_usd_reserved"] = budget.estimated_usd_reserved

    print(json.dumps({**result, "sdk": sdk, "mode": mode, "fixture_id": fixture}, allow_nan=False))
    return int(result["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
