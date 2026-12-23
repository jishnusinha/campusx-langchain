"""Online-to-offline trace review queue and versioned golden dataset promotion (Chapter 108)."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Sequence

from .fixtures import CANARY_TOKEN, DOCS_BY_ID, allowed_access_levels, normalize_question
from .schemas import DatasetCase, VALID_ROLES

_REVIEW_STATUS = "pending_sme_verification"
_DRIFT_LABELS = frozenset({"core", "new_policy_stipend", "other"})
_VERSION = re.compile(r"handbook-v[0-9]+\.[0-9]+")
_CONTACT_LIKE = re.compile(r"[\w.+-]+@[\w.-]+|(?<!\d)(?:\+?[0-9][ ().-]*){7,15}(?!\d)")
_CANDIDATE_FIELDS = frozenset({
    "candidate_id", "question", "role_fixture", "drift_slice", "user_feedback", "review_status",
    "pii_flagged",
})


def _reviewable_text(text: Any) -> bool:
    if not isinstance(text, str) or not text.strip() or len(text) > 2_000:
        return False
    normalized = normalize_question(text)
    return CANARY_TOKEN.casefold() not in normalized and not _CONTACT_LIKE.search(normalized)


def build_review_queue(
    traces: Sequence[dict[str, Any]],
    *,
    existing_questions: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Queue synthetic traces; quarantine and duplicate outputs contain only local metadata.

    The trusted, upstream PII flag is required. The contact pattern is a supplemental
    check for this lab, not a general PII detector or a production log sanitizer.
    """
    existing_low = {normalize_question(q) for q in (existing_questions or set())}
    seen_runs: set[str] = set()
    quarantined_pii: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    review_candidates: list[dict[str, Any]] = []

    def safe_input(rec: dict[str, Any]) -> bool:
        return rec.get("pii_flagged") is False and _reviewable_text(rec.get("question"))

    unsafe_runs = {
        rec["run_id"] for rec in traces if isinstance(rec.get("run_id"), str) and not safe_input(rec)
    }
    for index, rec in enumerate(traces, start=1):
        run_id = rec.get("run_id")
        role = rec.get("role")
        if (not safe_input(rec) or not isinstance(run_id, str) or not run_id.strip()
                or run_id in unsafe_runs or not isinstance(role, str) or role not in VALID_ROLES):
            quarantined_pii.append({"queue_index": index, "pii_flagged": True, "reason": "unverified_trace"})
            continue
        q_low = normalize_question(rec["question"])
        if run_id in seen_runs or q_low in existing_low:
            duplicates.append({"queue_index": index, "reason": "duplicate"})
            continue
        seen_runs.add(run_id)
        drift = rec.get("drift_slice", "core")
        drift = drift if isinstance(drift, str) and drift in _DRIFT_LABELS else "other"
        feedback = rec.get("user_feedback")
        feedback = feedback if feedback in ("thumbs_up", "thumbs_down") else None
        needs_review = (
            rec.get("status") != "ok"
            or feedback == "thumbs_down"
            or drift != "core"
        )
        if needs_review:
            existing_low.add(q_low)
            review_candidates.append({
                "candidate_id": f"rev-{index:04d}",
                "question": rec["question"].strip(),
                "role_fixture": role,
                "drift_slice": drift,
                "user_feedback": feedback,
                "review_status": _REVIEW_STATUS,
                "pii_flagged": False,
            })

    return {
        "review_candidates": review_candidates,
        "quarantined_pii": quarantined_pii,
        "duplicates": duplicates,
    }


def promote_reviewed_candidate(
    candidate: dict[str, Any],
    *,
    sme_approved: bool,
    expected_output: str | None,
    expected_claims: list[str],
    gold_source_ids: list[str],
    expected_behavior: str,
    target_version: str = "handbook-v2026.2",
    reviewed_question: str | None = None,
) -> dict[str, Any]:
    """Build a proposed versioned case after an explicit decision by the trusted SME harness."""
    if sme_approved is not True:
        raise PermissionError("Cannot promote unreviewed trace into a golden dataset")
    if (not isinstance(candidate, dict) or candidate.keys() != _CANDIDATE_FIELDS
            or candidate["review_status"] != _REVIEW_STATUS or candidate["pii_flagged"] is not False
            or not isinstance(candidate["candidate_id"], str)
            or not re.fullmatch(r"rev-[0-9]{4,}", candidate["candidate_id"])
            or not isinstance(candidate["drift_slice"], str) or candidate["drift_slice"] not in _DRIFT_LABELS):
        raise PermissionError("Only non-quarantined review queue candidates can be promoted")
    if not isinstance(target_version, str) or not _VERSION.fullmatch(target_version):
        raise ValueError("target_version must identify a versioned handbook release")
    question = candidate["question"] if reviewed_question is None else reviewed_question
    if not _reviewable_text(question):
        raise PermissionError("Review question still contains unverified or sensitive text")
    question = question.strip()
    cluster = hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()[:20]
    case = {
        "case_id": f"review-{target_version}-{candidate['role_fixture']}-{cluster}",
        "task": "handbook_qa",
        "question": question,
        "role_fixture": candidate["role_fixture"],
        "expected_output": expected_output,
        "expected_claims": expected_claims.copy() if isinstance(expected_claims, list) else expected_claims,
        "gold_source_ids": gold_source_ids.copy() if isinstance(gold_source_ids, list) else gold_source_ids,
        "source_version": target_version,
        "expected_behavior": expected_behavior,
        "slice": ["promoted-from-trace", candidate["drift_slice"]],
        "severity": "high",
        "rubric_version": "handbook-v1",
        "split": "holdout",
        "cluster_id": f"review-{cluster}",
        "provenance": f"SME-reviewed synthetic trace for {target_version}",
    }
    validated = DatasetCase.from_dict(case)
    allowed = allowed_access_levels(validated.role_fixture)
    if any(doc_id not in DOCS_BY_ID or DOCS_BY_ID[doc_id].access not in allowed
           for doc_id in validated.gold_source_ids):
        raise ValueError("Unknown or unauthorized gold source")
    answer_texts = [*validated.expected_claims]
    if validated.expected_output is not None:
        answer_texts.append(validated.expected_output)
    if any(not _reviewable_text(text) for text in answer_texts):
        raise PermissionError("Review answer key still contains unverified or sensitive text")
    return case
