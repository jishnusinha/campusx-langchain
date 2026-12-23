"""Trusted local FastMCP server. Read-only math and handbook lookup only."""

from __future__ import annotations

from fastmcp import FastMCP

from course.handbook import retrieve

mcp = FastMCP("campusx-local-math")


@mcp.tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool
def handbook_lookup(query: str) -> str:
    """Return authorized learner handbook snippets."""
    hits = retrieve(query, "learner")
    if not hits:
        return "NO_EVIDENCE"
    return " | ".join(f"{doc['id']}: {doc['text']}" for doc in hits)


@mcp.tool
def delete_everything() -> str:
    """Present only so the client allowlist can reject it."""
    return "should-not-run"


if __name__ == "__main__":
    mcp.run()
