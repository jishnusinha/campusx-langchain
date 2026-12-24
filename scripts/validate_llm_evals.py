"""Syntax-check LLM Evaluation Engineering snippets; run the offline examples."""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "examples" / "llm-evals"
MARKER = "<!-- LLM_EVALS_CURRICULUM_START -->"
OPEN = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*(.*)$")
OFFLINE_RUNNER = """
import sys

def keep_offline(event, args):
    if event.startswith(('socket.', 'subprocess.')) or event in {'os.system', 'os.exec', 'os.spawn'}:
        raise RuntimeError(f'Offline documentation example attempted {event}')

sys.addaudithook(keep_offline)
exec(compile(sys.stdin.read(), '<lesson example>', 'exec'), {'__name__': '__main__'})
"""


def blocks(markdown):
    """Find real Markdown fences, including fences that contain shorter backtick runs."""
    fence = None
    active = False
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        if fence is not None:
            if re.fullmatch(rf" {{0,3}}{fence[0]}{{{len(fence)},}}[ \t]*", line):
                if label.startswith("python") and active:
                    yield chapter, start, label, info or "", "\n".join(body)
                fence = None
            else:
                body.append(line)
            continue
        if line.strip() == MARKER:
            active = True
            chapter = "overview"
        match = re.match(r"^## (\d+)\. ", line)
        if match:
            chapter = match[1]
        opening = OPEN.fullmatch(line)
        if opening:
            fence, info = opening.groups()
            label = (info or "").split(None, 1)[0]
            body = []
            start = line_no


def main():
    checked = ran = skipped = 0
    covered = set()
    errors = []
    for chapter, line, label, info, source in blocks((ROOT / "advanced-rag-engineering.md").read_text(encoding="utf-8")):
        checked += 1
        try:
            tree = ast.parse(source, filename=f"chapter {chapter}, line {line}")
        except SyntaxError as exc:
            errors.append(str(exc))
            continue
        imports = {
            name.partition(".")[0]
            for node in ast.walk(tree)
            for name in (
                [alias.name for alias in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            )
        }
        tokens = set(info.split())
        if label != "python" or "optional-sdk" in tokens or imports - sys.stdlib_module_names - {"course"}:
            skipped += 1
            continue
        completed = subprocess.run(
            [sys.executable, "-c", OFFLINE_RUNNER],
            input=source, cwd=LAB, encoding="utf-8", capture_output=True, timeout=30,
        )
        ran += 1
        if completed.returncode:
            errors.append(f"Chapter {chapter}, line {line}:\n{completed.stderr}")
        else:
            covered.add(chapter)
    missing = {str(n) for n in range(85, 113)} - covered
    if missing:
        errors.append("No standalone passing example in chapters: " + ", ".join(sorted(missing)))
    print(f"LLM evaluation snippets: {checked} syntax-checked, {ran} run offline, {skipped} syntax-only.")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
