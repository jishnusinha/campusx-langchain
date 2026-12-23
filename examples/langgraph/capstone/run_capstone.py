"""Run the offline capstone. From examples/langgraph: python capstone/run_capstone.py"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.sqlite import SqliteSaver

from course.capstone import build_capstone, resume


def main() -> None:
    path = Path(tempfile.gettempdir()) / "campusx-capstone-demo.sqlite"
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    app = build_capstone(saver)
    config = {"configurable": {"thread_id": "demo-1"}}
    answered = app.invoke(
        {
            "question": "What is the 2026 leave policy in India?",
            "role": "learner",
            "user_id": "u1",
            "audit": [],
        },
        config=config,
    )
    print(answered["status"], answered["citations"])
    ticket_config = {"configurable": {"thread_id": "demo-2"}}
    paused = app.invoke(
        {
            "question": "Please open a ticket about leave",
            "role": "learner",
            "user_id": "u1",
            "audit": [],
        },
        config=ticket_config,
    )
    print("paused", "__interrupt__" in paused)
    done = resume(app, "demo-2", "reject")
    print(done["status"], done["receipt"])
    conn.close()


if __name__ == "__main__":
    main()
