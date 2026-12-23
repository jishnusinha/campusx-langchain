"""Optional Streamlit UI. GitHub Pages cannot host this process.

Run from examples/langgraph after installing requirements-optional.txt:
  streamlit run chat_app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_app.backend import history, reply
from course.chat_app import ThreadRegistry

st.set_page_config(page_title="CampusX LangGraph chat lab")
st.title("Local LangGraph chat lab")

if "registry" not in st.session_state:
    st.session_state.registry = ThreadRegistry()
    st.session_state.user_id = "local-demo-user"
    st.session_state.thread_id = st.session_state.registry.new_thread(st.session_state.user_id)
    st.session_state.display = []

registry: ThreadRegistry = st.session_state.registry
user_id = st.session_state.user_id

if st.sidebar.button("New chat"):
    st.session_state.thread_id = registry.new_thread(user_id)
    st.session_state.display = []

if st.sidebar.button("Clear display"):
    st.session_state.display = []

for thread_id, title in registry.list_threads(user_id):
    if st.sidebar.button(title, key=thread_id):
        registry.require_owner(user_id, thread_id)
        st.session_state.thread_id = thread_id
        st.session_state.display = history(thread_id)

for item in st.session_state.display:
    with st.chat_message(item["role"]):
        st.write(item["content"])

prompt = st.chat_input("Ask the offline echo backend")
if prompt:
    registry.require_owner(user_id, st.session_state.thread_id)
    answer = reply(st.session_state.thread_id, prompt)
    st.session_state.display.append({"role": "user", "content": prompt})
    st.session_state.display.append({"role": "assistant", "content": answer})
    st.rerun()
