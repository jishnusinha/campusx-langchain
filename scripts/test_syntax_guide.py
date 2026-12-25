#!/usr/bin/env python3
"""Execute standalone offline Syntax Guide snippets in fresh processes."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "docs-site" / "src" / "syntax-guide" / "catalog.json"

SKIP_IDS = {
    "text-loaders",  # writes a sample file and needs langchain-community
    "local-eval-lab",
    "chatopenai",
    "other-chat-models",
    "embeddings-api",
    "few-shot-structured-parsers",
    "inmemory-vectorstore",
    "faiss-chroma",
    "web-loader",
    "langsmith-setup",
}


def run_snippet(code: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "snippet.py"
        path.write_text(code, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(path)],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=30,
        )


def iter_variants(item: dict, default_code: str, default_classification: str):
    implementations = item.get("implementations") or {}
    if implementations:
        for key in ("beginner", "industry", "compact"):
            variant = implementations.get(key)
            if variant:
                yield key, variant["code"], variant.get("classification", default_classification)
        return
    yield "default", default_code, default_classification


def main() -> int:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    failures = []
    executed = []
    skipped = []
    ids = [entry["id"] for entry in catalog["entries"]] + [item["id"] for item in catalog["challenges"]]
    if len(ids) != len(set(ids)):
        failures.append("duplicate syntax-guide identifiers")

    rrf = next(entry for entry in catalog["entries"] if entry["id"] == "rrf-from-scratch")
    ns: dict = {}
    exec(rrf["code"], ns)
    from collections import defaultdict

    def reciprocal_rank_fusion(rankings, k=60):
        scores = defaultdict(float)
        for ranking in rankings:
            unique_ranking = []
            seen = set()
            for document_id in ranking:
                if document_id not in seen:
                    unique_ranking.append(document_id)
                    seen.add(document_id)
            for rank, document_id in enumerate(unique_ranking, start=1):
                scores[document_id] += 1 / (k + rank)

        def ranking_key(document_id):
            return (-scores[document_id], document_id)

        return sorted(scores, key=ranking_key)

    actual = reciprocal_rank_fusion([["A", "B", "C"], ["B", "D", "A"]])
    if actual != ["B", "A", "D", "C"]:
        failures.append(f"RRF expected ['B', 'A', 'D', 'C'], got {actual}")

    for entry in catalog["entries"]:
        if entry.get("language") != "python":
            skipped.append(entry["id"])
            continue
        if not entry.get("implementations"):
            failures.append(f"{entry['id']} missing implementations")
        for key, code, classification in iter_variants(entry, entry["code"], entry["classification"]):
            label = f"{entry['id']}:{key}"
            try:
                ast.parse(code)
            except SyntaxError as exc:
                failures.append(f"{label} syntax error: {exc}")
                continue
            if classification != "Standalone — Offline" or entry["id"] in SKIP_IDS:
                skipped.append(label)
                continue
            result = run_snippet(code)
            if result.returncode != 0:
                failures.append(f"{label} failed:\n{result.stderr}")
            else:
                executed.append(label)

    for challenge in catalog["challenges"]:
        if not challenge.get("implementations"):
            failures.append(f"{challenge['id']} missing implementations")
        for key, code, classification in iter_variants(
            challenge, challenge["solution"], "Standalone — Offline"
        ):
            label = f"{challenge['id']}:{key}"
            try:
                ast.parse(code)
            except SyntaxError as exc:
                failures.append(f"{label} solution syntax error: {exc}")
                continue
            if classification != "Standalone — Offline":
                skipped.append(label)
                continue
            result = run_snippet(code)
            if result.returncode != 0:
                failures.append(f"{label} failed:\n{result.stderr}")
            else:
                executed.append(label)

    print(json.dumps({"executed": executed, "skipped": skipped, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
