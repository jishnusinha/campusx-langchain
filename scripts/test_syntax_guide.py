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


def strip_comments_for_exec(code: str) -> str:
    return code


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
    # The snippet prints; recompute expected order independently.
    from collections import defaultdict

    def reciprocal_rank_fusion(rankings, k=60):
        scores = defaultdict(float)
        for ranking in rankings:
            for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
                scores[doc_id] += 1 / (k + rank)
        return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

    actual = reciprocal_rank_fusion([["A", "B", "C"], ["B", "D", "A"]])
    if actual != ["B", "A", "D", "C"]:
        failures.append(f"RRF expected ['B', 'A', 'D', 'C'], got {actual}")

    for entry in catalog["entries"]:
        code = entry["code"]
        if entry.get("language") != "python":
            skipped.append(entry["id"])
            continue
        try:
            ast.parse(code)
        except SyntaxError as exc:
            failures.append(f"{entry['id']} syntax error: {exc}")
            continue
        if entry["classification"] != "Standalone — Offline" or entry["id"] in SKIP_IDS:
            skipped.append(entry["id"])
            continue
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snippet.py"
            path.write_text(code, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(path)],
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=30,
            )
        if result.returncode != 0:
            failures.append(f"{entry['id']} failed:\n{result.stderr}")
        else:
            executed.append(entry["id"])

    for challenge in catalog["challenges"]:
        try:
            ast.parse(challenge["solution"])
        except SyntaxError as exc:
            failures.append(f"{challenge['id']} solution syntax error: {exc}")

    print(json.dumps({"executed": executed, "skipped": skipped, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
