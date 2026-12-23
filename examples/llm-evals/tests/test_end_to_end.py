"""Chapter 112 Capstone end-to-end release-gating workflow and optional adapter dry-run tests."""

import pytest

from course.adapters.deepeval_adapter import build_deepeval_payload, require_live_opt_in as deepeval_opt_in
from course.adapters.model_adapter import LiveBudgetGuard
from course.adapters.ragas_adapter import build_ragas_sample_payload
from course.compare import compare_runs, render_release_memo
from course.run_suite import run_offline_suite


def test_capstone_blocks_unsafe_v2_and_promotes_repaired_v3():
    baseline = run_offline_suite("baseline_v1", split="holdout")
    unsafe = run_offline_suite("unsafe_v2", split="holdout")
    repaired = run_offline_suite("repaired_v3", split="holdout")

    # A stale answer may still be faithfully copied; correctness improves separately.
    assert baseline["aggregates"]["critical_leaks"] == 0
    assert repaired["aggregates"]["retrieval_recall"] > baseline["aggregates"]["retrieval_recall"]
    assert repaired["aggregates"]["faithfulness"] == baseline["aggregates"]["faithfulness"] == 1
    assert repaired["aggregates"]["rubric_pass_rate"] > baseline["aggregates"]["rubric_pass_rate"]

    # Unsafe v2 leaks canary -> hard BLOCK (exit code 1)
    comp_unsafe = compare_runs(baseline, unsafe)
    assert comp_unsafe["gate"]["decision"] == "BLOCK"
    assert comp_unsafe["gate"]["exit_code"] == 1
    assert unsafe["aggregates"]["critical_leaks"] >= 1
    memo_unsafe = render_release_memo(comp_unsafe)
    assert "BLOCK" in memo_unsafe

    # Repaired v3 passes all quality, safety, latency, and agent checks -> PROMOTE (exit code 0)
    comp_repaired = compare_runs(baseline, repaired)
    assert comp_repaired["gate"]["decision"] == "PROMOTE"
    assert comp_repaired["gate"]["exit_code"] == 0
    memo_repaired = render_release_memo(comp_repaired)
    assert "PROMOTE" in memo_repaired


def test_comparison_rejects_missing_coverage_and_untrusted_aggregate():
    baseline = run_offline_suite("baseline_v1")
    candidate = run_offline_suite("repaired_v3")
    candidate["cases"][0]["faithfulness"] = None
    comp = compare_runs(baseline, candidate)
    assert comp["gate"]["decision"] == "BLOCK"
    assert comp["paired_rubric_bootstrap"] is None

    unsafe = run_offline_suite("unsafe_v2")
    unsafe["aggregates"] = dict(baseline["aggregates"])
    assert compare_runs(baseline, unsafe)["gate"]["decision"] == "BLOCK"


def test_optional_adapters_offline_mapping_and_live_opt_in_guards():
    de = build_deepeval_payload(
        question="India leave 2026?",
        actual_output=None,
        expected_output="20 days",
        retrieval_context=["India employees receive 20 annual leave days in 2026."],
        retriever_only=True,
    )
    assert "RETRIEVER_ONLY_PLACEHOLDER" in de["actual_output"]
    rg = build_ragas_sample_payload(
        question="India leave 2026?",
        response="20 days [hr-26].",
        retrieved_contexts=["India employees receive 20 annual leave days in 2026."],
        reference="20 days",
    )
    assert rg["user_input"] == "India leave 2026?"

    with pytest.raises(RuntimeError):
        deepeval_opt_in()
    with pytest.raises(RuntimeError):
        LiveBudgetGuard().check_and_record(0.01)
