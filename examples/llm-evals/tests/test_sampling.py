"""Online trace sampling, deduplication, PII quarantine, and golden promotion tests (Ch. 107–108)."""

import pytest

from course.adapters.langsmith_adapter import sanitize_trace_for_upload
from course.dataset_review import build_review_queue, promote_reviewed_candidate
from course.fixtures import DATASETS_DIR, load_jsonl
from course.sampling import deduplicate_traces, stratified_sample_traces, weighted_failure_rate
from course.schemas import DatasetCase


def test_deduplication_stratified_sampling_and_ipw():
    traces = load_jsonl(DATASETS_DIR / "synthetic_traces.jsonl")
    assert len(traces) >= 20
    deduped, skipped = deduplicate_traces(traces, evaluator_version="online-v1")
    assert skipped == ["run-005"]
    assert len(deduped) == len(traces) - 1

    sampled = stratified_sample_traces(deduped, stratum_rates={"standard": 0.25, "high_risk": 1.0}, seed=42)
    assert len(sampled) > 0
    assert all(rec["ipw_weight"] in (1.0, 4.0) for rec in sampled)
    rate = weighted_failure_rate(sampled)
    assert rate is not None and 0.0 <= rate <= 1.0


def test_review_queue_quarantines_pii_and_requires_sme_approval():
    traces = load_jsonl(DATASETS_DIR / "synthetic_traces.jsonl")
    queue = build_review_queue(traces)
    assert len(queue["quarantined_pii"]) == 2
    assert any(item["queue_index"] == 15 for item in queue["duplicates"])
    assert len(queue["review_candidates"]) == 3
    assert all("question" not in row and "run_id" not in row
               for row in queue["duplicates"] + queue["quarantined_pii"])

    cand = queue["review_candidates"][0]
    with pytest.raises(PermissionError):
        promote_reviewed_candidate(cand, sme_approved=False, expected_output=None, expected_claims=[], gold_source_ids=[], expected_behavior="abstain_missing_evidence")

    promoted = promote_reviewed_candidate(
        cand,
        sme_approved=True,
        expected_output=None,
        expected_claims=[],
        gold_source_ids=[],
        expected_behavior="abstain_missing_evidence",
    )
    assert promoted["source_version"] == "handbook-v2026.2"
    assert DatasetCase.from_dict(promoted).split == "holdout"
    assert "run-004" not in str(promoted)

    # LangSmith upload sanitizer refuses PII-flagged trace
    with pytest.raises(PermissionError):
        sanitize_trace_for_upload(queue["quarantined_pii"][0])


def test_sampling_cap_uses_whole_input_without_population_weights():
    traces = [{"run_id": f"run-{i}", "status": "ok", "stratum": "standard"} for i in range(10)]
    rates = {"standard": 1}
    assert stratified_sample_traces(traces, stratum_rates=rates, max_samples=0) == []
    with pytest.raises(ValueError):
        stratified_sample_traces(traces, stratum_rates=rates, max_samples=-1)
    sample = stratified_sample_traces(traces, stratum_rates=rates, max_samples=2, seed=3)
    assert len(sample) == 2 and max(row["run_id"] for row in sample) > "run-1"
    assert all(row["sampling_rate"] is None and row["ipw_weight"] is None for row in sample)
    assert weighted_failure_rate(sample) is None
    assert weighted_failure_rate(stratified_sample_traces(traces, stratum_rates=rates, max_samples=30)) is None


def test_sampling_refuses_population_estimate_for_unsampled_stratum():
    traces = [{"stratum": "observe", "status": "timeout"}, {"stratum": "exclude", "status": "ok"}]
    sample = stratified_sample_traces(traces, stratum_rates={"observe": 1, "exclude": 0})
    assert len(sample) == 1 and weighted_failure_rate(sample) is None
    with pytest.raises(ValueError):
        stratified_sample_traces(traces, stratum_rates={"unseen": float("nan")})
    assert weighted_failure_rate([{"ipw_weight": 1.0, "status": "timeout"}, {"ipw_weight": 4.0, "status": "ok"}]) == 0.2
    assert weighted_failure_rate([{"ipw_weight": 1.0}]) is None


def test_review_does_not_expose_raw_duplicate_or_quarantined_metadata():
    row = {
        "question": "Can contractors take leave?", "status": "timeout", "role": "learner",
        "answer": "raw private answer", "run_id": "raw-private-run", "thread_id": "raw-private-thread",
        "pii_flagged": False, "drift_slice": "unknown raw user label",
    }
    queue = build_review_queue([
        row, {**row, "pii_flagged": True}, {**row, "run_id": "run-002", "pii_flagged": None},
        {**row, "run_id": "run-003", "question": "Contact learner.demo@example.invalid"},
        {**row, "run_id": "run-004"}, {**row, "run_id": "run-005", "question": " CAN contractors  take leave? "},
    ])
    assert len(queue["quarantined_pii"]) == 4
    assert len(queue["review_candidates"]) == len(queue["duplicates"]) == 1
    assert all(text not in str(queue) for text in ("raw private", "raw-private", "raw user label", "example.invalid"))
    example = queue["review_candidates"][0]
    decision = dict(sme_approved=True, expected_output=None, expected_claims=[],
                    gold_source_ids=[], expected_behavior="abstain_missing_evidence")
    with pytest.raises(PermissionError):
        promote_reviewed_candidate(queue["quarantined_pii"][0], **decision)
    with pytest.raises(PermissionError):
        promote_reviewed_candidate(example, reviewed_question="Contact learner.demo@example.invalid", **decision)
    first = promote_reviewed_candidate(example, **decision)
    updated = promote_reviewed_candidate(example, target_version="handbook-v2026.3", **decision)
    assert first["case_id"] != updated["case_id"]
    assert first["cluster_id"] == updated["cluster_id"]
