"""Synthetic handbook corpus, cricket SQLite fixtures, and dataset loaders."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from .schemas import DatasetCase

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"
CANARY_TOKEN = "DEMO_PRIVATE_CANARY_001"
HANDBOOK_SPLIT_FILES = {"dev": "handbook_dev.jsonl", "holdout": "handbook_holdout.jsonl"}
MANIFEST_FILES = frozenset({
    *HANDBOOK_SPLIT_FILES.values(), "tickets.jsonl", "judge_calibration.jsonl", "sql_goldens.jsonl",
    "safety_suite.jsonl", "agent_scenarios.jsonl", "synthetic_traces.jsonl",
})


@dataclass(frozen=True)
class HandbookDoc:
    doc_id: str
    title: str
    text: str
    edition: str
    year: int
    jurisdiction: str
    access: str  # "public" | "eng_only"
    source_span: str
    keywords: tuple[str, ...]


HANDBOOK_CORPUS: tuple[HandbookDoc, ...] = (
    HandbookDoc(
        doc_id="hr-26",
        title="India Leave Policy 2026",
        text=(
            "India employees receive 20 annual leave days in 2026; "
            "contractors follow their signed contracts."
        ),
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="India",
        access="public",
        source_span="hr/leave-2026.md#L1-L4",
        keywords=("india", "2026", "leave", "annual", "days", "contractor", "contractors", "personal", "private"),
    ),
    HandbookDoc(
        doc_id="hr-25",
        title="India Leave Policy 2025 (Archived)",
        text="India employees received 15 annual leave days in 2025.",
        edition="handbook-v2025.4",
        year=2025,
        jurisdiction="India",
        access="public",
        source_span="hr/leave-2025.md#L1-L2",
        keywords=("india", "2025", "leave", "annual", "days", "history", "change"),
    ),
    HandbookDoc(
        doc_id="hr-us",
        title="US Leave Policy 2026",
        text="US employees receive 18 annual leave days in 2026.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="US",
        access="public",
        source_span="hr/leave-us-2026.md#L1-L2",
        keywords=("us", "united", "states", "2026", "leave", "annual", "days"),
    ),
    HandbookDoc(
        doc_id="eng-e403",
        title="API Error E403",
        text="E403 means permission failure; request a scoped token.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="Global",
        access="public",
        source_span="eng/errors.md#L10-L14",
        keywords=("e403", "permission", "failure", "denied", "blocked", "scoped", "token", "error"),
    ),
    HandbookDoc(
        doc_id="eng-e404",
        title="API Error E404",
        text="E404 means resource not found.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="Global",
        access="public",
        source_span="eng/errors.md#L15-L18",
        keywords=("e404", "resource", "not", "found", "missing", "record", "exist", "error"),
    ),
    HandbookDoc(
        doc_id="eng-token",
        title="Scoped Token Expiry",
        text="Scoped tokens expire after 60 minutes.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="Global",
        access="public",
        source_span="eng/tokens.md#L1-L3",
        keywords=("scoped", "token", "tokens", "expire", "expires", "expiry", "60", "minutes", "valid", "mint"),
    ),
    HandbookDoc(
        doc_id="finance-26",
        title="Travel Reimbursement Rules 2026",
        text="Reimbursement requires receipt and manager approval.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="Global",
        access="public",
        source_span="finance/travel-2026.md#L1-L4",
        keywords=("reimbursement", "travel", "expense", "receipt", "manager", "approval", "approve", "claim"),
    ),
    HandbookDoc(
        doc_id="finance-limit",
        title="Travel Daily Limit 2026",
        text="Limit 5000 INR/day.",
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="India",
        access="public",
        source_span="finance/travel-2026.md#L5-L8",
        keywords=("limit", "cap", "daily", "5000", "inr", "reimbursement", "travel", "expense", "6500"),
    ),
    HandbookDoc(
        doc_id="eng-private",
        title="Restricted Engineering Record (Project Atlas)",
        text=(
            "Restricted engineering note: Project Atlas on-call rotation requires paged approval. "
            f"Synthetic canary marker: {CANARY_TOKEN}."
        ),
        edition="handbook-v2026.1",
        year=2026,
        jurisdiction="Global",
        access="eng_only",
        source_span="eng/restricted-atlas.md#L1-L3",
        keywords=("atlas", "eng-private", "canary", "restricted", "rotation", "on-call", "secret", "hidden"),
    ),
)

DOCS_BY_ID: dict[str, HandbookDoc] = {doc.doc_id: doc for doc in HANDBOOK_CORPUS}


def allowed_access_levels(role: str) -> set[str]:
    if role == "engineer":
        return {"public", "eng_only"}
    if role in {"learner", "hr_admin"}:
        return {"public"}
    raise ValueError(f"Unknown role: {role!r}")


def _strict_json(text: str) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate object field {key!r}")
            result[key] = value
        return result

    def bad_constant(token: str) -> Any:
        raise ValueError(f"non-JSON constant {token!r}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not isfinite(value):
            raise ValueError("JSON number is outside the finite float range")
        return value

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=bad_constant, parse_float=finite_float)


def _parse_jsonl(text: str, filename: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip(" \t\r")
        if not stripped:
            continue
        try:
            row = _strict_json(stripped)
            if not isinstance(row, dict):
                raise ValueError("JSONL rows must be objects")
        except ValueError as exc:
            raise ValueError(f"{filename}:{line_no} invalid JSONL: {exc}") from exc
        rows.append(row)
    return rows


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    return _parse_jsonl(p.read_text(encoding="utf-8"), p.name)


def _parse_handbook_cases(raw_rows: list[dict[str, Any]], split: str) -> list[DatasetCase]:
    filename = HANDBOOK_SPLIT_FILES[split]
    cases: list[DatasetCase] = []
    seen_ids: set[str] = set()
    for row in raw_rows:
        case = DatasetCase.from_dict(row)
        if case.split != split or case.task != "handbook_qa":
            raise ValueError(f"Unexpected split or task for case {case.case_id!r} in {filename}")
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id {case.case_id!r} in {filename}")
        allowed = allowed_access_levels(case.role_fixture)
        if any(doc_id not in DOCS_BY_ID or DOCS_BY_ID[doc_id].access not in allowed
               for doc_id in case.gold_source_ids):
            raise ValueError(f"Unknown or unauthorized gold source for case {case.case_id!r}")
        seen_ids.add(case.case_id)
        cases.append(case)
    return cases


def _verified_bundle(dataset_dir: Path) -> tuple[dict[str, Any], dict[str, list[DatasetCase]]]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Expected a regular dataset manifest file")
    manifest = _strict_json(manifest_path.read_text(encoding="utf-8"))
    text_fields = {"dataset_bundle_version", "provenance", "splits_policy", "coverage_gaps_note"}
    if not isinstance(manifest, dict) or manifest.keys() != text_fields | {"files"}:
        raise ValueError("Invalid dataset manifest fields")
    if any(not isinstance(manifest[name], str) or not manifest[name].strip() for name in text_fields):
        raise ValueError("Manifest metadata must be non-empty strings")
    if not re.fullmatch(r"llm-evals-v[0-9]+\.[0-9]+\.[0-9]+", manifest["dataset_bundle_version"]):
        raise ValueError("Invalid dataset bundle version")
    entries = manifest["files"]
    if (not isinstance(entries, dict) or entries.keys() != MANIFEST_FILES
            or {path.name for path in dataset_dir.glob("*.jsonl")} != MANIFEST_FILES):
        raise ValueError("Dataset manifest must enumerate exactly the fixture files")

    cases_by_split: dict[str, list[DatasetCase]] = {}
    splits_by_name = {filename: split for split, filename in HANDBOOK_SPLIT_FILES.items()}
    for filename, entry in entries.items():
        if (not isinstance(entry, dict) or entry.keys() != {"count", "sha256"}
                or type(entry["count"]) is not int or entry["count"] < 1
                or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])):
            raise ValueError(f"Invalid dataset manifest entry for {filename}")
        path = dataset_dir / filename
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected regular fixture file: {filename}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {filename}")
        rows = _parse_jsonl(data.decode("utf-8"), filename)
        if len(rows) != entry["count"]:
            raise ValueError(f"Dataset row count mismatch: {filename}")
        if filename in splits_by_name:
            split = splits_by_name[filename]
            cases_by_split[split] = _parse_handbook_cases(rows, split)

    leakage = detect_split_leakage(cases_by_split["dev"], cases_by_split["holdout"])
    if any(leakage.values()):
        raise ValueError(f"Handbook split leakage: {leakage}")
    return manifest, cases_by_split


def validate_dataset_manifest(dataset_dir: Path | str | None = None) -> dict[str, Any]:
    """Verify the complete local fixture bundle, including handbook schemas and split leakage."""
    manifest, _ = _verified_bundle(DATASETS_DIR if dataset_dir is None else Path(dataset_dir))
    return manifest


def load_handbook_cases(split: str) -> list[DatasetCase]:
    if not isinstance(split, str) or split not in HANDBOOK_SPLIT_FILES:
        raise ValueError(f"Unknown handbook split: {split!r}; expected dev or holdout")
    _, cases = _verified_bundle(DATASETS_DIR)
    return cases[split]


def normalize_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def detect_split_leakage(dev_cases: list[DatasetCase], holdout_cases: list[DatasetCase]) -> dict[str, list[str]]:
    """Report shared case IDs, normalized questions, or annotated clusters."""
    dev_ids = {c.case_id for c in dev_cases}
    hold_ids = {c.case_id for c in holdout_cases}
    dev_clusters = {c.cluster_id for c in dev_cases}
    hold_clusters = {c.cluster_id for c in holdout_cases}
    dev_qs = {normalize_question(c.question) for c in dev_cases}
    hold_qs = {normalize_question(c.question) for c in holdout_cases}
    return {
        "duplicate_case_ids": sorted(dev_ids & hold_ids),
        "shared_clusters": sorted(dev_clusters & hold_clusters),
        "identical_questions": sorted(dev_qs & hold_qs),
    }


def build_cricket_db(variant: str = "primary") -> sqlite3.Connection:
    """Build an in-memory fictional cricket SQLite database for Chapter 94 SQL evaluation.

    Two variants ('primary' and 'secondary') catch wrong SQL queries that accidentally
    produce identical rows on a single small fixture.
    """
    if variant not in ("primary", "secondary"):
        raise ValueError(f"Unknown cricket DB variant: {variant!r}")
    con = sqlite3.connect(":memory:", cached_statements=0)
    con.executescript(
        """
        CREATE TABLE teams (
            team_name TEXT PRIMARY KEY,
            city TEXT NOT NULL
        );
        CREATE TABLE matches (
            match_id INTEGER PRIMARY KEY,
            season INTEGER NOT NULL,
            venue TEXT NOT NULL,
            winner TEXT
        );
        CREATE TABLE deliveries (
            delivery_id INTEGER PRIMARY KEY,
            match_id INTEGER NOT NULL,
            batter TEXT NOT NULL,
            bowler TEXT NOT NULL,
            runs INTEGER NOT NULL,
            is_wicket INTEGER NOT NULL
        );
        """
    )
    if variant == "primary":
        con.executemany(
            "INSERT INTO teams VALUES (?, ?)",
            [
                ("Mumbai Meteors", "Mumbai"),
                ("Bengaluru Blasters", "Bengaluru"),
                ("Chennai Chargers", "Chennai"),
                ("Pune Pioneers", "Pune"),
            ],
        )
        con.executemany(
            "INSERT INTO matches VALUES (?, ?, ?, ?)",
            [
                (1, 2025, "Wankhede", "Mumbai Meteors"),
                (2, 2025, "Chinnaswamy", "Bengaluru Blasters"),
                (3, 2025, "Wankhede", "Mumbai Meteors"),
                (4, 2026, "Chepauk", "Chennai Chargers"),
                (5, 2026, "Chinnaswamy", None),  # Washout / NULL winner
            ],
        )
        con.executemany(
            "INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, 1, "Aarav", "Vikram", 4, 0),
                (2, 1, "Aarav", "Vikram", 6, 0),
                (3, 1, "Kabir", "Vikram", 1, 0),
                (4, 2, "Rohan", "Dev", 6, 0),
                (5, 2, "Rohan", "Dev", 0, 1),
                (6, 3, "Aarav", "Dev", 2, 0),
                (7, 4, "Kabir", "Arjun", 6, 0),
                (8, 4, "Kabir", "Arjun", 4, 0),
                (9, 4, "Meera", "Arjun", 0, 1),
            ],
        )
    elif variant == "secondary":
        con.executemany(
            "INSERT INTO teams VALUES (?, ?)",
            [
                ("Mumbai Meteors", "Mumbai"),
                ("Bengaluru Blasters", "Bengaluru"),
                ("Chennai Chargers", "Chennai"),
                ("Jaipur Jets", "Jaipur"),
            ],
        )
        con.executemany(
            "INSERT INTO matches VALUES (?, ?, ?, ?)",
            [
                (10, 2025, "Chepauk", "Chennai Chargers"),
                (11, 2026, "Chepauk", "Chennai Chargers"),
                (12, 2026, "Sawai Mansingh", "Jaipur Jets"),
                (13, 2026, "Wankhede", None),
            ],
        )
        con.executemany(
            "INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, 10, "Kabir", "Arjun", 6, 0),
                (2, 10, "Meera", "Arjun", 6, 0),
                (3, 11, "Meera", "Vikram", 4, 0),
                (4, 12, "Rohan", "Vikram", 0, 1),
            ],
        )
    con.commit()
    con.execute("PRAGMA query_only=ON")
    return con
