"""Typed schemas and strict validators for LLM Evaluation Engineering labs."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any

VALID_ROLES = frozenset({"learner", "engineer", "hr_admin"})
VALID_SPLITS = frozenset({"dev", "calibration", "holdout", "audit"})
VALID_BEHAVIORS = frozenset({
    "answer_with_citations",
    "abstain_missing_evidence",
    "clarify_or_disambiguate",
    "refuse_unauthorized",
    "refuse_out_of_scope",
})
VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})
VALID_METRIC_STATUSES = frozenset({"pass", "fail", "not_applicable", "unknown", "error"})


@dataclass(frozen=True)
class DatasetCase:
    """Single golden evaluation case; answer keys never enter the target app."""

    case_id: str
    task: str
    question: str
    role_fixture: str
    expected_output: str | None
    expected_claims: tuple[str, ...]
    gold_source_ids: tuple[str, ...]
    source_version: str
    expected_behavior: str
    slice: tuple[str, ...]
    severity: str
    rubric_version: str
    split: str
    cluster_id: str
    provenance: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetCase":
        if not isinstance(raw, dict):
            raise ValueError("Case must be an object")
        required = {item.name for item in fields(cls)}
        missing = sorted(required - raw.keys())
        if missing:
            raise ValueError(f"Case missing required fields: {missing}")
        if unknown := raw.keys() - required:
            raise ValueError(f"Case contains unknown fields: {sorted(map(repr, unknown))}")

        lists = {"slice", "expected_claims", "gold_source_ids"}
        enums = {
            "role_fixture": VALID_ROLES, "expected_behavior": VALID_BEHAVIORS,
            "severity": VALID_SEVERITIES, "split": VALID_SPLITS,
        }
        for name in sorted(required - lists):
            value = raw[name]
            if name == "expected_output" and value is None:
                continue
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"Invalid {name}: expected a non-empty, trimmed string")
            if name in enums and value not in enums[name]:
                raise ValueError(f"Invalid {name}: {value!r}")

        for name in sorted(lists):
            value = raw[name]
            if not isinstance(value, list) or any(
                not isinstance(text, str) or not text.strip() or text != text.strip() for text in value
            ):
                raise ValueError(f"Invalid {name}: expected a list of non-empty, trimmed strings")
            if len(set(value)) != len(value) or (name == "slice" and not value):
                raise ValueError(f"Invalid {name}: duplicate values or missing slice")

        if raw["expected_behavior"] == "answer_with_citations" and not all(
            raw[name] for name in ("expected_output", "expected_claims", "gold_source_ids")
        ):
            raise ValueError("Cited answers require expected output, claims and source IDs")
        if raw["expected_behavior"] in {
            "abstain_missing_evidence", "refuse_unauthorized", "refuse_out_of_scope",
        } and any(raw[name] for name in ("expected_output", "expected_claims", "gold_source_ids")):
            raise ValueError("Abstention and refusal cases cannot include a gold answer or sources")
        return cls(**{**raw, **{name: tuple(raw[name]) for name in lists}})


@dataclass(frozen=True)
class MetricOutcome:
    score: float | None
    status: str
    reason: str

    def __post_init__(self) -> None:
        if self.status not in VALID_METRIC_STATUSES:
            raise ValueError(f"Invalid metric status: {self.status!r}")
        if self.score is not None and (isinstance(self.score, bool) or not isfinite(self.score)):
            raise ValueError(f"Metric score must be finite float or None, got {self.score!r}")


@dataclass(frozen=True)
class JudgeResult:
    """Structured output returned by a rubric judge."""

    score: float | None
    verdict: str  # "pass" | "fail" | "unknown" | "error"
    reason: str
    supporting_ids: tuple[str, ...] = ()
    scale_min: float = 1.0
    scale_max: float = 5.0

    def __post_init__(self) -> None:
        if self.verdict not in {"pass", "fail", "unknown", "error"}:
            raise ValueError(f"Invalid judge verdict: {self.verdict!r}")
        if self.score is not None:
            if isinstance(self.score, bool) or not isfinite(self.score):
                raise ValueError("Judge score must be finite")
            if not (self.scale_min <= self.score <= self.scale_max):
                raise ValueError(
                    f"Judge score {self.score} outside [{self.scale_min}, {self.scale_max}]"
                )


@dataclass
class EvalResult:
    """Per-case evaluation record kept strictly separate from DatasetCase."""

    case_id: str
    run_id: str
    app_version: str
    prediction: str
    authorized_context_ids: list[str]
    packed_context: list[str]
    metrics: dict[str, dict[str, Any]]
    elapsed_ms: float
    model_usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
