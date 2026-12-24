#!/usr/bin/env python3
"""Find local course imports whose setup comments name the wrong lab directory."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs-site" / "src" / "content" / "advanced-rag.md"

LABS = {
    "examples/llm-evals": ROOT / "examples" / "llm-evals" / "course",
    "examples/langgraph": ROOT / "examples" / "langgraph" / "course",
    "examples/langsmith": ROOT / "examples" / "langsmith" / "course",
}


def module_exists(lab: str, module: str) -> bool:
    rel = module.replace(".", "/")
    base = LABS[lab]
    return (base / f"{rel}.py").exists() or (base / rel / "__init__.py").exists() or (
        lab == "examples/langgraph" and module.startswith("chat_app")
    )


def owners(module: str) -> list[str]:
    found = []
    for lab in LABS:
        if module_exists(lab, module):
            found.append(lab)
    if module.startswith("chat_app"):
        found.append("examples/langgraph")
    return found


def main() -> None:
    text = MD.read_text(encoding="utf-8")
    fences = list(re.finditer(r"```python[^\n]*\n(.*?)```", text, re.S))
    mismatches = []
    for match in fences:
        code = match.group(1)
        imports = re.findall(r"^(?:from|import)\s+(course(?:\.\w+)*|chat_app(?:\.\w+)*)", code, re.M)
        if not imports:
            continue
        setup_dir = None
        for lab in LABS:
            if lab in code:
                setup_dir = lab
                break
        line = text[: match.start()].count("\n") + 1
        for module in imports:
            labs = owners(module)
            if setup_dir and labs and setup_dir not in labs:
                mismatches.append((line, module, setup_dir, labs))
            elif not setup_dir:
                mismatches.append((line, module, None, labs))
    print(f"mismatches {len(mismatches)}")
    for item in mismatches:
        print(item)


if __name__ == "__main__":
    main()
