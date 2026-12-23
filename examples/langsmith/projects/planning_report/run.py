"""Chapter 82 local planning report with stable export."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from course.planner import deterministic_plan, export_markdown, run_send_plan, run_workers


def run_report(folder: Path) -> dict:
    plan = deterministic_plan()
    text = run_send_plan(plan)
    assert run_workers(plan, finish_order=["t2", "t1"]) == text
    path = export_markdown(text, folder)
    return {"path": str(path), "text": text}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "output"
    print(run_report(out)["text"])
