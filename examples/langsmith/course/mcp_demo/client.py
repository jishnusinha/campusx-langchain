"""Discover local MCP tools and enforce a server+tool allowlist."""

from __future__ import annotations

import asyncio

from langchain.mcp import MCPAdapter

from course.mcp_demo.server import mcp

ALLOWLIST = {("campusx-local-math", "add"), ("campusx-local-math", "handbook_lookup")}


def tool_text(result) -> str:
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return str(result[0].get("text", ""))
    return str(result)


async def discover_and_call(name: str, args: dict) -> dict:
    async with MCPAdapter(mcp) as adapter:
        tools = await adapter.list_tools()
        discovered = {tool.name: tool for tool in tools}
        if ("campusx-local-math", name) not in ALLOWLIST:
            raise PermissionError(f"tool {name} is not allowlisted")
        if name not in discovered:
            raise KeyError(name)
        raw = await discovered[name].ainvoke(args)
        return {"name": name, "text": tool_text(raw), "discovered": sorted(discovered)}


def call_allowed(name: str, args: dict) -> dict:
    return asyncio.run(discover_and_call(name, args))
