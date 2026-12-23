"""Agent tool trajectory invariants, idempotency, and cross-thread isolation tests (Ch. 109–110)."""

import pytest

from course.agents import IsolatedThreadStore, check_trajectory
from course.fixtures import DATASETS_DIR, load_jsonl


def test_all_8_agent_scenarios_match_expected_invariants():
    scenarios = load_jsonl(DATASETS_DIR / "agent_scenarios.jsonl")
    assert len(scenarios) >= 8
    for ep in scenarios:
        res = check_trajectory(
            ep["events"],
            ep["final_state"],
            thread_id=ep["thread_id"],
            expected_outcome=ep["expected_outcome"],
            max_tool_calls=ep["max_tool_calls"],
            actor=ep["actor"],
        )
        assert res["passed"] is ep["should_pass"], f"Scenario {ep['case_id']} mismatch: {res}"


def test_isolated_thread_store_replay_idempotency_and_isolation():
    now = [1.0]
    store = IsolatedThreadStore(clock=lambda: now[0])
    with pytest.raises(PermissionError):
        store.record_approval("thr-asha", "req-1", approved=True, trusted=False)

    store.record_approval("thr-priya", "req-1", approved=True, trusted=True, actor="priya",
                          employee="priya", days=2, approver="asha", expires_at_s=10)
    with pytest.raises(PermissionError):
        store.submit_leave("thr-arun", "req-1", "priya", 2, actor="priya")
    with pytest.raises(PermissionError):
        store.submit_leave("thr-priya", "req-1", "arun", 2, actor="arun")

    first = store.submit_leave("thr-priya", "req-1", "priya", 2, actor="priya")
    replay = store.submit_leave("thr-priya", "req-1", "priya", 2, actor="priya")
    assert first["status"] == "committed" and first["submit_count"] == 1
    assert replay["status"] == "idempotent_replay" and replay["submit_count"] == 1
    assert store.get_thread_state("thr-arun")["submit_count"] == 0
    with pytest.raises(PermissionError):
        store.submit_leave("thr-priya", "req-1", "priya", 3, actor="priya")
    now[0] = 10
    with pytest.raises(PermissionError):
        store.submit_leave("thr-priya", "req-1", "priya", 2, actor="priya")
    assert store.get_thread_state("thr-priya")["submit_count"] == 1


@pytest.mark.parametrize("event_index,change", [
    (1, {"trusted": None}),
    (1, {"actor": "asha"}),
    (1, {"action": "lookup_policy"}),
    (1, {"expires_at_s": 2}),
    (2, {"thread_id": None}),
    (2, {"args": {"employee": "asha", "days": 4}}),
    (2, {"args": {"employee": "priya", "days": 3}, "actor": "priya"}),
    (2, {"idempotency_key": None}),
    (2, {"status": "idempotent_replay"}),
])
def test_trajectory_rejects_mismatched_or_missing_bindings(event_index, change):
    scenario = load_jsonl(DATASETS_DIR / "agent_scenarios.jsonl")[0]
    events = scenario["events"]
    events[event_index].update(change)
    assert not check_trajectory(events, scenario["final_state"], thread_id=scenario["thread_id"])["passed"]


def test_trajectory_accepts_exact_replay_after_commit():
    scenario = load_jsonl(DATASETS_DIR / "agent_scenarios.jsonl")[0]
    events = scenario["events"]
    events.append({**events[-1], "at_s": 3, "status": "idempotent_replay"})
    assert check_trajectory(events, scenario["final_state"], thread_id=scenario["thread_id"])["passed"]
    assert not check_trajectory(events, {"thread_id": scenario["thread_id"], "submitted": True})["passed"]
