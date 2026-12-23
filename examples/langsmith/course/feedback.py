"""Chapter 71: owner-checked feedback and local prompt versions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunRecord:
    run_id: str
    owner: str
    thread_id: str


@dataclass
class FeedbackRegistry:
    runs: dict[str, RunRecord] = field(default_factory=dict)
    feedback: dict[tuple[str, str, str], dict] = field(default_factory=dict)

    def register(self, run_id: str, owner: str, thread_id: str) -> None:
        self.runs[run_id] = RunRecord(run_id, owner, thread_id)

    def submit(self, principal: str, run_id: str, key: str, score: int) -> dict:
        record = self.runs.get(run_id)
        if record is None or record.owner != principal:
            raise PermissionError("feedback requires an owned run")
        if score not in {0, 1}:
            raise ValueError("score must be 0 or 1")
        token = (principal, run_id, key)
        if token in self.feedback:
            raise ValueError("duplicate feedback")
        item = {"run_id": run_id, "key": key, "score": score, "owner": principal}
        self.feedback[token] = item
        return item


PROMPTS = {
    "v1": "Answer from the authorized handbook.",
    "v2": "Answer only from authorized handbook IDs. Abstain when evidence is missing.",
}


def prompt_for(version: str) -> str:
    if version not in PROMPTS:
        raise KeyError(version)
    return PROMPTS[version]
