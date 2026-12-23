"""Chapters 81-82: structured plan, Send workers and evidence packs."""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Annotated, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import NotRequired, TypedDict

EVIDENCE = Path(__file__).resolve().parents[1] / "fixtures" / "research_evidence.json"


class RouterDecision(BaseModel):
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: list[str] = Field(default_factory=list)
    needs_research: bool

    @model_validator(mode="after")
    def consistent(self) -> "RouterDecision":
        if self.mode == "closed_book" and self.needs_research:
            raise ValueError("closed_book cannot require external research")
        if self.needs_research and not self.queries:
            raise ValueError("research requires at least one query")
        if any(not query.strip() for query in self.queries):
            raise ValueError("empty research query")
        return self


class Task(BaseModel):
    id: str
    position: int
    goal: str
    bullets: list[str] = Field(default_factory=list)
    target_words: int = 40
    allowed_source_ids: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    title: str
    audience: str
    tone: str
    tasks: list[Task]

    @field_validator("tasks")
    @classmethod
    def unique_tasks(cls, tasks: list[Task]) -> list[Task]:
        if not tasks:
            raise ValueError("empty plan")
        if len(tasks) > 3:
            raise ValueError("too many tasks")
        ids = [task.id for task in tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task id")
        return tasks


class EvidenceItem(BaseModel):
    id: str
    url: str
    title: str
    snippet: str
    source: str


def load_evidence() -> list[EvidenceItem]:
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    return [EvidenceItem.model_validate(item) for item in payload["sources"]]


def dedup_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    seen = set()
    kept = []
    for item in items:
        key = item.url.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept


def deterministic_plan() -> Plan:
    return Plan(
        title="Leave policy brief",
        audience="new employees",
        tone="plain",
        tasks=[
            Task(id="t1", position=1, goal="state the 2026 leave rule", allowed_source_ids=["src-leave"]),
            Task(id="t2", position=2, goal="warn that contractors differ", allowed_source_ids=["src-leave"]),
        ],
    )


def _section_for(task: Task, evidence: dict[str, EvidenceItem]) -> str:
    missing = [source for source in task.allowed_source_ids if source not in evidence]
    if missing:
        return f"{task.position}. Insufficient evidence."
    snippet = evidence[task.allowed_source_ids[0]].snippet
    return f"{task.position}. {task.goal}: {snippet} [{task.allowed_source_ids[0]}]"


def run_workers(plan: Plan, finish_order: list[str] | None = None) -> str:
    evidence = {item.id: item for item in dedup_evidence(load_evidence())}
    order = finish_order or [task.id for task in plan.tasks]
    sections = {}
    for task_id in order:
        task = next(item for item in plan.tasks if item.id == task_id)
        sections[task.id] = _section_for(task, evidence)
    ordered = [sections[task.id] for task in sorted(plan.tasks, key=lambda item: item.position)]
    return "\n".join(ordered)


class PlanGraphState(TypedDict):
    tasks: list[dict]
    sections: Annotated[list[dict], operator.add]
    report: NotRequired[str]


def _fanout(state: PlanGraphState):
    return [Send("worker", task) for task in state["tasks"]]


def _worker(task: dict) -> dict:
    evidence = {item.id: item for item in dedup_evidence(load_evidence())}
    parsed = Task.model_validate(task)
    return {
        "sections": [
            {
                "id": parsed.id,
                "position": parsed.position,
                "text": _section_for(parsed, evidence),
            }
        ]
    }


def _join(state: PlanGraphState) -> dict:
    ordered = sorted(state["sections"], key=lambda item: item["position"])
    return {"report": "\n".join(item["text"] for item in ordered)}


def build_send_graph():
    graph = StateGraph(PlanGraphState)
    graph.add_node("worker", _worker)
    graph.add_node("join", _join)
    graph.add_conditional_edges(START, _fanout)
    graph.add_edge("worker", "join")
    graph.add_edge("join", END)
    return graph.compile()


def run_send_plan(plan: Plan | None = None) -> str:
    chosen = plan or deterministic_plan()
    result = build_send_graph().invoke(
        {"tasks": [task.model_dump() for task in chosen.tasks], "sections": []}
    )
    return result["report"]


def plan_assets(requested: int = 0, cap: int = 3) -> list[str]:
    """Image-free default. Optional assets stay capped and are not generated here."""
    if requested < 0 or cap < 0 or requested > cap:
        raise ValueError("image budget exceeded")
    return []


class ReportHistory:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {}

    def save(self, user: str, run_id: str, text: str) -> None:
        self.rows.setdefault(user, []).append({"run_id": run_id, "text": text})

    def list_for(self, user: str) -> list[dict]:
        return list(self.rows.get(user, []))


def safe_export_name(name: str) -> str:
    if Path(name).name != name or ".." in name or not name.endswith(".md"):
        raise ValueError("unsafe export path")
    return name


def export_markdown(text: str, folder: Path, name: str = "report.md") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / safe_export_name(name)
    target.write_text(text, encoding="utf-8")
    return target
