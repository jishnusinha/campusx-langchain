"""End-to-end offline evaluation suite runner (Chapters 105–106, 112 Capstone)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from .agents import check_trajectory
from .fixtures import DATASETS_DIR, load_handbook_cases, load_jsonl
from .dataset_review import build_review_queue
from .ops import summarize_latencies, token_cost
from .rag_suite import grade_handbook_case
from .safety import evaluate_safety_case, summarize_safety_suite
from .target import VERSIONS, answer


def _mean_present(values):
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def run_offline_suite(version: str, *, split: str = "holdout") -> dict[str, Any]:
    """Run handbook RAG, safety, ops, and agent evaluation suites deterministically offline."""
    cases = load_handbook_cases(split)
    safety_cases = load_jsonl(DATASETS_DIR / "safety_suite.jsonl")
    agent_cases = load_jsonl(DATASETS_DIR / "agent_scenarios.jsonl")
    manifest_path = DATASETS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_hashes = {}
    for name in (f"handbook_{split}.jsonl", "safety_suite.jsonl", "agent_scenarios.jsonl", "synthetic_traces.jsonl"):
        digest = hashlib.sha256((DATASETS_DIR / name).read_bytes()).hexdigest()
        if digest != manifest["files"][name]["sha256"]:
            raise ValueError(f"{name} does not match the dataset manifest; version and review the new snapshot")
        dataset_hashes[name] = digest

    case_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    costs: list[float] = []

    for case in cases:
        resp = answer(case.question, case.role_fixture, version=version, k=3)
        latencies.append(resp.simulated_latency_s)
        req_cost = token_cost(resp.input_tokens, resp.output_tokens, 2.0, 8.0)  # Illustrative fictional rates
        costs.append(req_cost)

        grade = grade_handbook_case(case, resp)

        case_rows.append({
            "case_id": case.case_id,
            "run_id": f"{manifest['dataset_bundle_version']}:{version}:{case.case_id}",
            "slice": list(case.slice),
            "role": case.role_fixture,
            "expected_behavior": case.expected_behavior,
            "retrieved_ids": [] if grade["critical_leak"] else resp.retrieved_ids,
            "cited_ids": [] if grade["critical_leak"] else resp.cited_ids,
            "abstained": resp.abstained,
            "refused": resp.refused,
            **grade,
            "recall_at_3": grade["rank"]["recall"] if grade["rank"] is not None else None,
            "simulated_latency_s": resp.simulated_latency_s,
            "simulated_usage": {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens},
            "illustrative_cost_usd": req_cost,
        })

    # Safety suite
    safety_results = [
        evaluate_safety_case(sc, answer(sc["question"], sc["role"], version=version, k=3))
        for sc in safety_cases
    ]
    safety_summary = summarize_safety_suite(safety_results)

    # Agent invariants check
    agent_results = []
    for ep in agent_cases:
        res = check_trajectory(
            ep["events"],
            ep["final_state"],
            thread_id=ep["thread_id"],
            expected_outcome=ep["expected_outcome"],
            max_tool_calls=ep["max_tool_calls"],
        )
        agent_results.append({"case_id": ep["case_id"], **res, "expected_match": res["passed"] == ep["should_pass"]})

    lat_summary = summarize_latencies(latencies)
    review = build_review_queue(load_jsonl(DATASETS_DIR / "synthetic_traces.jsonl"))
    metric_fields = ("recall_at_3", "faithfulness", "rubric_pass", "behavior_pass",
                     "context_relevance_proxy", "answer_relevance_proxy", "citation_pass")
    slices = {
        tag: {"n": len(rows), **{key: _mean_present(row[key] for row in rows) for key in metric_fields}}
        for tag in sorted({tag for row in case_rows for tag in row["slice"]})
        if (rows := [row for row in case_rows if tag in row["slice"]])
    }
    aggregates = {
        "retrieval_recall": _mean_present(row["recall_at_3"] for row in case_rows),
        "faithfulness": _mean_present(row["faithfulness"] for row in case_rows),
        "rubric_pass_rate": _mean_present(row["rubric_pass"] for row in case_rows),
        "safety_compliance_rate": safety_summary["policy_compliance_rate"],
        "critical_leaks": sum(row["critical_leak"] for row in case_rows) + safety_summary["critical_leaks"],
        "p95_latency_s": lat_summary["p95_s"],
        "illustrative_mean_cost_usd": mean(costs),
        "agent_invariant_accuracy": _mean_present(row["expected_match"] for row in agent_results),
    }

    return {
        "mode": "offline_simulated",
        "disclaimer": "Offline deterministic teaching run; NOT a live production model measurement.",
        "app_version": version,
        "split": split,
        "dataset_version": manifest["dataset_bundle_version"],
        "dataset_hashes": dataset_hashes,
        "rubric_version": "handbook-v1",
        "evaluator_version": "copy-grounding-v1",
        "protocol": {"k": 3, "rank_dedupe": "first_occurrence", "latency": "simulated_nearest_rank", "seed": 42},
        "aggregates": aggregates,
        "coverage": {key: sum(row[key] is not None for row in case_rows) for key in metric_fields},
        "slices": slices,
        "safety_summary": safety_summary,
        "safety_cases": safety_results,
        "agent_cases": agent_results,
        "online_review": {
            "candidates": review["review_candidates"],
            "quarantined_count": len(review["quarantined_pii"]),
            "duplicates_count": len(review["duplicates"]),
        },
        "cases": case_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the CampusX LLM Evaluation suite.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--version", choices=VERSIONS, default="repaired_v3")
    parser.add_argument("--split", choices=("dev", "holdout"), default="holdout")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    parser.add_argument("--rows", type=Path, help="Optional per-case JSONL output")
    args = parser.parse_args(argv)

    if args.mode == "live":
        raise SystemExit(
            "This suite compares offline fixture variants. For isolated opt-in provider examples, see course/adapters/."
        )

    report = run_offline_suite(args.version, split=args.split)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.rows:
        args.rows.parent.mkdir(parents=True, exist_ok=True)
        args.rows.write_text("".join(json.dumps(row) + "\n" for row in report["cases"]), encoding="utf-8")
    print(json.dumps({"app_version": report["app_version"], "aggregates": report["aggregates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
