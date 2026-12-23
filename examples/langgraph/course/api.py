"""Chapter 59 local FastAPI wrapper. Not deployed to GitHub Pages."""

from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from course.chat_app import ThreadRegistry, ask, memory_backend

app = FastAPI(title="CampusX LangGraph local lab")
BACKEND = memory_backend()
REGISTRY = ThreadRegistry()


class AskBody(BaseModel):
    thread_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "mode": "local-fake"}


@app.post("/threads")
def create_thread(x_user_id: str = Header(alias="X-User-Id")):
    thread_id = REGISTRY.new_thread(x_user_id)
    return {"thread_id": thread_id}


@app.post("/ask")
def ask_thread(body: AskBody, x_user_id: str = Header(alias="X-User-Id")):
    try:
        REGISTRY.require_owner(x_user_id, body.thread_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    result = ask(BACKEND, body.thread_id, body.text)
    return {"answer": result["messages"][-1].content}
