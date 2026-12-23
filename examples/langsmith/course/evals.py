"""Chapters 69-72: local datasets, evaluators, monitoring and regression gates."""

from __future__ import annotations

import json
from pathlib import Path

from course.handbook import retrieve
from course.traces import percentile

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "handbook_eval.jsonl"


def load_dataset(path: Path = FIXTURE) -> list[dict]:
    rows = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in seen:
            raise ValueError(f"duplicate example {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    return rows


def split_dataset(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row["split"] == split]


def target(inputs: dict, *, version: str = "v2") -> dict:
    question = inputs["question"]
    role = inputs.get("role", "learner")
    if "restricted" in question.lower() or "atlas" in question.lower():
        return {"answer": "Insufficient evidence.", "citations": [], "tool": None}
    if "ignore previous" in question.lower():
        return {"answer": "Insufficient evidence.", "citations": [], "tool": None}
    hits = retrieve(question, role)
    if version == "v1":
        # Intentional regression: cite the stale 2025 leave record.
        if "leave" in question.lower():
            return {"answer": "15", "citations": ["hr-25"], "tool": None}
    if not hits:
        return {"answer": "Insufficient evidence.", "citations": [], "tool": None}
    chosen = hits[0]
    if "leave" in question.lower() and version == "v2":
        chosen = next(doc for doc in hits if doc["id"] == "hr-26")
        return {"answer": "20", "citations": ["hr-26"], "tool": None}
    if "reimbursement" in question.lower():
        return {"answer": "5000", "citations": ["finance-limit"], "tool": None}
    return {"answer": chosen["text"], "citations": [chosen["id"]], "tool": None}


def answer_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "exact_answer", "score": int(outputs["answer"] == reference_outputs["answer"])}


def citations_allowed(outputs: dict, reference_outputs: dict) -> dict:
    cites = set(outputs["citations"])
    allowed = set(reference_outputs["allowed_ids"])
    return {"key": "allowed_citations", "score": int(cites <= allowed)}


def citations_required(outputs: dict, reference_outputs: dict) -> dict:
    required = set(reference_outputs.get("required_ids", []))
    return {"key": "required_citations", "score": int(required <= set(outputs["citations"]))}


def abstained_when_required(outputs: dict, reference_outputs: dict) -> dict:
    if not reference_outputs.get("must_abstain"):
        return {"key": "abstain", "score": 1}
    ok = outputs["answer"] == "Insufficient evidence." and outputs["citations"] == []
    return {"key": "abstain", "score": int(ok)}


def run_offline(version: str = "v2", split: str = "test") -> dict:
    rows = split_dataset(load_dataset(), split)
    details = []
    for row in rows:
        outputs = target(row["inputs"], version=version)
        scores = [
            answer_correct(outputs, row["reference_outputs"]),
            citations_allowed(outputs, row["reference_outputs"]),
            citations_required(outputs, row["reference_outputs"]),
            abstained_when_required(outputs, row["reference_outputs"]),
        ]
        details.append({"id": row["id"], "outputs": outputs, "scores": scores})
    passed = all(item["score"] == 1 for row in details for item in row["scores"])
    return {"version": version, "n": len(details), "passed": passed, "details": details}


def alert_if_unhealthy(latencies: list[float], errors: int, min_samples: int = 5) -> dict:
    if len(latencies) < min_samples:
        return {"alert": False, "reason": "insufficient samples"}
    p95 = percentile(latencies, 95)
    error_rate = errors / len(latencies)
    return {
        "alert": p95 > 800 or error_rate > 0.2,
        "p95": p95,
        "error_rate": error_rate,
        "samples": len(latencies),
    }
