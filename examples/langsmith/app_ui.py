"""Optional local Streamlit view. Not imported by the default pytest suite.

GitHub Pages cannot run this file. It shows safe status and cited text only.
"""

from __future__ import annotations

from course.planner import deterministic_plan, run_send_plan
from course.tool_chat import run_tool_chat, safe_status


def visible_tool_result(text: str) -> dict:
    result = run_tool_chat(text)
    return {"answer": result["answer"], "status": safe_status(result["status"])}


def visible_plan() -> str:
    return run_send_plan(deterministic_plan())


def main() -> None:
    import streamlit as st

    st.title("CampusX local agent labs")
    st.caption("Offline demo. No provider key. Tracing stays off unless you opt in elsewhere.")
    prompt = st.text_input("Tool prompt", "calc:add:2:3")
    if st.button("Run tool chat"):
        payload = visible_tool_result(prompt)
        st.write(payload["answer"])
        st.write(payload["status"])
    if st.button("Run planning report"):
        st.text(visible_plan())


if __name__ == "__main__":
    main()
