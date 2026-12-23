"""Chapter 84 local capstone. Tracing stays off unless the learner opts in."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from course.approvals import resume_approval, start_approval
from course.config import force_offline
from course.traces import sanitized_metadata
from course.crag import run_crag
from course.evals import run_offline
from course.feedback import FeedbackRegistry
from course.handbook import HANDBOOK
from course.memory import PreferenceStore
from course.traces import chat_trace_counts


def run_capstone() -> dict:
    force_offline()
    docs = {doc["id"]: doc for doc in HANDBOOK}
    answered = run_crag(
        "2026 India leave",
        [(docs["hr-26"], 0.92), (docs["hr-25"], 0.2)],
        role="learner",
    )
    paused = start_approval("capstone-thread")
    rejected = resume_approval(paused["app"], paused["config"], {"decision": "reject"})
    store = PreferenceStore()
    store.put("user-1", "tone", "plain", consent=True)
    feedback = FeedbackRegistry()
    feedback.register("run-1", "user-1", "capstone-thread")
    feedback.submit("user-1", "run-1", "grounding", 1)
    evaluation = run_offline("v2", "test")
    regression = run_offline("v1", "test")
    return {
        "answer_citations": answered["citations"],
        "verdict": answered["verdict"],
        "reject_status": rejected.get("status"),
        "memory": store.get("user-1", "tone").value["fact"],
        "threads": chat_trace_counts(),
        "eval_passed": evaluation["passed"],
        "regression_blocked": not regression["passed"],
        "trace_metadata": sanitized_metadata({"thread_id": "capstone-thread", "api_key": "secret"}),
    }


if __name__ == "__main__":
    print(run_capstone())
