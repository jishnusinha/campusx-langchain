#!/usr/bin/env python3
"""Extract and statically audit documentation Python snippets."""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs-site" / "src" / "content" / "advanced-rag.md"
TSX_DIR = ROOT / "docs-site" / "src" / "pages"
OUT_DIR = ROOT / "scripts" / "audit-output"

BUILTINS = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)
BUILTINS.update(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__loader__",
        "__annotations__",
        "print",
        "open",
        "len",
        "range",
        "enumerate",
        "zip",
        "map",
        "filter",
        "sorted",
        "reversed",
        "min",
        "max",
        "sum",
        "abs",
        "round",
        "int",
        "float",
        "str",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "bytes",
        "bytearray",
        "object",
        "type",
        "isinstance",
        "issubclass",
        "getattr",
        "setattr",
        "hasattr",
        "callable",
        "iter",
        "next",
        "any",
        "all",
        "repr",
        "format",
        "hash",
        "id",
        "input",
        "vars",
        "dir",
        "globals",
        "locals",
        "super",
        "property",
        "staticmethod",
        "classmethod",
        "Exception",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "RuntimeError",
        "AssertionError",
        "NotImplementedError",
        "StopIteration",
        "OSError",
        "FileNotFoundError",
        "ImportError",
        "ModuleNotFoundError",
        "AttributeError",
        "NameError",
        "TimeoutError",
        "PermissionError",
        "ConnectionError",
        "KeyboardInterrupt",
        "SystemExit",
        "BaseException",
        "True",
        "False",
        "None",
        "Ellipsis",
        "NotImplemented",
        "help",
        "exec",
        "eval",
        "compile",
        "memoryview",
        "complex",
        "frozenset",
        "slice",
        "divmod",
        "pow",
        "ord",
        "chr",
        "hex",
        "oct",
        "bin",
        "ascii",
        "breakpoint",
    }
)

IMPORT_TO_PACKAGE = {
    "langchain_openai": "langchain-openai",
    "langchain_core": "langchain-core",
    "langchain_community": "langchain-community",
    "langchain_text_splitters": "langchain-text-splitters",
    "langchain_chroma": "langchain-chroma",
    "langchain_anthropic": "langchain-anthropic",
    "langchain_google_genai": "langchain-google-genai",
    "langchain_huggingface": "langchain-huggingface",
    "langchain_experimental": "langchain-experimental",
    "langchain": "langchain",
    "langgraph": "langgraph",
    "langsmith": "langsmith",
    "rank_bm25": "rank-bm25",
    "sentence_transformers": "sentence-transformers",
    "dotenv": "python-dotenv",
    "numpy": "numpy",
    "np": "numpy",
    "pandas": "pandas",
    "faiss": "faiss-cpu",
    "chromadb": "chromadb",
    "pydantic": "pydantic",
    "sqlalchemy": "sqlalchemy",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "httpx": "httpx",
    "requests": "requests",
    "bs4": "beautifulsoup4",
    "pypdf": "pypdf",
    "tiktoken": "tiktoken",
    "yaml": "pyyaml",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "transformers": "transformers",
    "huggingface_hub": "huggingface-hub",
    "openai": "openai",
    "anthropic": "anthropic",
    "deepeval": "deepeval",
    "ragas": "ragas",
    "streamlit": "streamlit",
    "pytest": "pytest",
    "fastmcp": "fastmcp",
    "mcp": "mcp",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "matplotlib": "matplotlib",
    "networkx": "networkx",
    "tenacity": "tenacity",
    "redis": "redis",
    "psycopg": "psycopg",
    "psycopg2": "psycopg2-binary",
}

STDLIB = {
    "abc",
    "argparse",
    "asyncio",
    "base64",
    "collections",
    "contextlib",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "functools",
    "hashlib",
    "hmac",
    "html",
    "http",
    "io",
    "itertools",
    "json",
    "logging",
    "math",
    "operator",
    "os",
    "pathlib",
    "pickle",
    "queue",
    "random",
    "re",
    "secrets",
    "shutil",
    "sqlite3",
    "statistics",
    "string",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "threading",
    "time",
    "typing",
    "typing_extensions",
    "unittest",
    "uuid",
    "warnings",
    "weakref",
    "xml",
    "zipfile",
    "__future__",
    "concurrent",
    "inspect",
    "traceback",
    "pprint",
    "heapq",
    "bisect",
    "array",
    "struct",
    "socket",
    "ssl",
    "urllib",
    "email",
    "mimetypes",
    "platform",
    "getpass",
    "glob",
    "fnmatch",
    "stat",
    "errno",
    "signal",
    "multiprocessing",
    "ctypes",
    "importlib",
    "pkgutil",
    "types",
    "numbers",
    "fractions",
    "cmath",
    "graphlib",
    "zoneinfo",
    "calendar",
    "locale",
    "gettext",
    "codecs",
    "unicodedata",
    "stringprep",
    "readline",
    "rlcompleter",
    "difflib",
    "tomllib",
    "configparser",
    "netrc",
    "xdrlib",
    "plistlib",
    "hmac",
    "secrets",
    "keyword",
    "token",
    "tokenize",
    "ast",
    "symtable",
    "symbol",
    "dis",
    "pickletools",
    "tabnanny",
    "pyclbr",
    "py_compile",
    "compileall",
    "code",
    "codeop",
    "zipimport",
    "pkgutil",
    "modulefinder",
    "runpy",
    "parser",
    "traceback",
    "gc",
    "inspect",
    "site",
    "warnings",
    "contextlib",
    "abc",
    "atexit",
    "traceback",
    "future",
    "builtins",
    "dataclasses",
    "contextvars",
    "typing",
}


def opening_fence(line: str):
    match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
    if not match or (match.group(1)[0] == "`" and "`" in match.group(2)):
        return None
    return match.group(1), match.group(2).strip()


def closes_fence(line: str, marker: str) -> bool:
    match = re.match(r"^ {0,3}(`{3,}|~{3,})[ \t]*$", line)
    return bool(match and match.group(1)[0] == marker[0] and len(match.group(1)) >= len(marker))


def extract_markdown_blocks(source: str, path: str):
    lines = source.replace("\r\n", "\n").split("\n")
    blocks = []
    i = 0
    chapter = "overview"
    heading = "overview"
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            heading = line[3:].strip()
            m = re.match(r"^(\d+)\.", heading)
            if m:
                chapter = f"ch-{m.group(1)}"
        fence = opening_fence(line)
        if fence:
            marker, info = fence
            language = (info.split() or ["text"])[0]
            body = []
            start = i + 1
            i += 1
            while i < len(lines) and not closes_fence(lines[i], marker):
                body.append(lines[i])
                i += 1
            blocks.append(
                {
                    "file": path,
                    "source": "markdown",
                    "chapter": chapter,
                    "heading": heading,
                    "language": language,
                    "info": info,
                    "code": "\n".join(body),
                    "line": start,
                    "title": heading,
                }
            )
        i += 1
    return blocks


def unescape_js_template(raw: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            mapping = {"n": "\n", "t": "\t", "r": "\r", "`": "`", "\\": "\\", "$": "$"}
            out.append(mapping.get(nxt, nxt))
            i += 2
            continue
        out.append(raw[i])
        i += 1
    return "".join(out)


def extract_tsx_blocks(path: Path):
    text = path.read_text(encoding="utf-8")
    blocks = []
    pattern = re.compile(
        r"<CodeBlock\b([^>]*)(?:/>|>(.*?)</CodeBlock>)",
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        attrs = match.group(1)
        title_m = re.search(r'title="([^"]*)"', attrs)
        lang_m = re.search(r'language="([^"]*)"', attrs)
        code = None
        code_m = re.search(r"code=\{`([\s\S]*?)`\}", attrs)
        if code_m:
            code = unescape_js_template(code_m.group(1))
        else:
            str_m = re.search(r'code="([^"]*)"', attrs)
            if str_m:
                code = str_m.group(1)
        if code is None:
            continue
        line = text[: match.start()].count("\n") + 1
        blocks.append(
            {
                "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "source": "tsx",
                "chapter": path.stem,
                "heading": path.stem,
                "language": lang_m.group(1) if lang_m else "python",
                "info": lang_m.group(1) if lang_m else "python",
                "code": code,
                "line": line,
                "title": title_m.group(1) if title_m else path.stem,
            }
        )
    return blocks


class NameCollector(ast.NodeVisitor):
    def __init__(self):
        self.defined: set[str] = set()
        self.loaded: list[tuple[str, int]] = []
        self.imports: list[str] = []
        self.functions: set[str] = set()
        self.classes: set[str] = set()
        self.scope_stack: list[set[str]] = [set()]

    def _define(self, name: str):
        self.scope_stack[-1].add(name)
        self.defined.add(name)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            self._define(name)
            self.imports.append(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        module = node.module or ""
        self.imports.append(module)
        for alias in node.names:
            if alias.name == "*":
                continue
            self._define(alias.asname or alias.name)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._define(node.name)
        self.functions.add(node.name)
        self.scope_stack.append(set())
        for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            self._define(arg.arg)
        if node.args.vararg:
            self._define(node.args.vararg.arg)
        if node.args.kwarg:
            self._define(node.args.kwarg.arg)
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef):
        self._define(node.name)
        self.classes.add(node.name)
        self.scope_stack.append(set())
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()

    def visit_Lambda(self, node: ast.Lambda):
        self.scope_stack.append(set())
        for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            self._define(arg.arg)
        if node.args.vararg:
            self._define(node.args.vararg.arg)
        if node.args.kwarg:
            self._define(node.args.kwarg.arg)
        self.visit(node.body)
        self.scope_stack.pop()

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Store):
            self._define(node.id)
        elif isinstance(node.ctx, ast.Load):
            visible = set().union(*self.scope_stack)
            if node.id not in visible and node.id not in self.defined:
                self.loaded.append((node.id, node.lineno))

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        if node.name:
            self._define(node.name)
        self.generic_visit(node)

    def visit_With(self, node: ast.With):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self.visit(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)

    visit_AsyncWith = visit_With

    def visit_comprehension_scope(self, generators, extra_nodes):
        self.scope_stack.append(set())
        for gen in generators:
            self.visit(gen.iter)
            self.visit(gen.target)
            for if_ in gen.ifs:
                self.visit(if_)
        for node in extra_nodes:
            if node is not None:
                self.visit(node)
        self.scope_stack.pop()

    def visit_ListComp(self, node: ast.ListComp):
        self.visit_comprehension_scope(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp):
        self.visit_comprehension_scope(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp):
        self.visit_comprehension_scope(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp):
        self.visit_comprehension_scope(node.generators, [node.key, node.value])

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self.visit(node.value)
        self.visit(node.target)


def analyze_python(code: str):
    result = {
        "syntax_ok": False,
        "syntax_error": None,
        "undefined": [],
        "imports": [],
        "packages": [],
        "has_install_comment": False,
        "has_future": False,
        "classification_guess": "illustrative",
    }
    stripped = code.strip()
    first_lines = "\n".join(stripped.splitlines()[:8]).lower()
    result["has_install_comment"] = bool(
        re.search(r"^#\s*(install|setup|requires):", stripped, re.I | re.M)
    )
    try:
        tree = ast.parse(code)
        result["syntax_ok"] = True
    except SyntaxError as exc:
        result["syntax_error"] = f"{exc.msg} (line {exc.lineno})"
        # still try to guess classification
        if any(tok in stripped for tok in ("...", "…")) or stripped.count("\n") < 2:
            result["classification_guess"] = "illustrative"
        return result

    collector = NameCollector()
    collector.visit(tree)
    undefined = []
    seen = set()
    for name, lineno in collector.loaded:
        if name in BUILTINS or name in collector.defined:
            continue
        if name not in seen:
            undefined.append({"name": name, "line": lineno})
            seen.add(name)
    result["undefined"] = undefined
    result["imports"] = collector.imports
    packages = []
    for mod in collector.imports:
        root = mod.split(".")[0]
        if root in STDLIB or root == "":
            continue
        packages.append(IMPORT_TO_PACKAGE.get(root, root.replace("_", "-")))
    result["packages"] = sorted(set(packages))
    result["has_future"] = any(mod == "__future__" for mod in collector.imports)

    looks_complete = (
        result["syntax_ok"]
        and not undefined
        and ("def " in code or "class " in code or "print(" in code or ".invoke(" in code or "StateGraph" in code)
    )
    if looks_complete and not packages:
        result["classification_guess"] = "standalone-offline"
    elif looks_complete and packages:
        if any(p.startswith("course") or p == "course" for p in packages) or "from course" in code:
            result["classification_guess"] = "local-project"
        else:
            result["classification_guess"] = "standalone-api"
    elif undefined:
        result["classification_guess"] = "continuation"
    else:
        result["classification_guess"] = "illustrative"
    return result


def looks_like_python(code: str, language: str) -> bool:
    if language in {"python", "py"}:
        return True
    if language in {"text", "output", "json", "bash", "shell", "powershell", "sql", "mermaid", "markdown", "md", "yaml", "yml", "toml", "html", "javascript", "js", "ts", "typescript"}:
        return False
    return bool(re.search(r"^\s*(from |import |def |class |async def )", code, re.M))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = MD_PATH.read_text(encoding="utf-8")
    blocks = extract_markdown_blocks(md, "docs-site/src/content/advanced-rag.md")
    for path in sorted(TSX_DIR.rglob("*.tsx")):
        blocks.extend(extract_tsx_blocks(path))

    inventory = []
    lang_counts = Counter()
    for idx, block in enumerate(blocks, start=1):
        lang_counts[block["language"]] += 1
        entry = {
            "id": idx,
            "file": block["file"],
            "chapter": block["chapter"],
            "title": block["title"],
            "language": block["language"],
            "line": block["line"],
            "source": block["source"],
            "code_preview": block["code"][:180].replace("\n", " | "),
        }
        if looks_like_python(block["code"], block["language"]):
            analysis = analyze_python(block["code"])
            entry.update(analysis)
            issues = []
            if not analysis["syntax_ok"]:
                issues.append({"severity": "error", "message": analysis["syntax_error"]})
            if analysis["undefined"]:
                issues.append(
                    {
                        "severity": "error",
                        "message": "undefined names: "
                        + ", ".join(item["name"] for item in analysis["undefined"]),
                    }
                )
            if analysis["syntax_ok"] and not analysis["has_install_comment"] and analysis["classification_guess"] in {
                "standalone-offline",
                "standalone-api",
                "local-project",
            }:
                issues.append({"severity": "warning", "message": "missing setup/install comment"})
            entry["issues"] = issues
            entry["test_status"] = "static-only"
        else:
            entry["classification_guess"] = "non-python"
            entry["issues"] = []
            entry["test_status"] = "n/a"
        inventory.append(entry)

    python_entries = [e for e in inventory if e.get("syntax_ok") is not None or e["language"] in {"python", "py"}]
    summary = {
        "total_blocks": len(inventory),
        "language_counts": dict(lang_counts),
        "python_blocks": len([e for e in inventory if e["language"] in {"python", "py"} or looks_like_python("", e["language"])]),
        "syntax_errors": sum(1 for e in inventory if e.get("syntax_ok") is False),
        "undefined_name_blocks": sum(1 for e in inventory if e.get("undefined")),
        "missing_install_comments": sum(
            1
            for e in inventory
            if e.get("syntax_ok") and not e.get("has_install_comment")
        ),
        "classification_guesses": dict(Counter(e.get("classification_guess") for e in inventory)),
    }
    # recount python more carefully
    summary["python_blocks"] = sum(1 for e in inventory if e["language"] in {"python", "py"})

    catalog_path = ROOT / "docs-site" / "src" / "syntax-guide" / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_failures = []
    catalog_checked = 0
    for item in catalog["entries"] + catalog["challenges"]:
        if item.get("language", "python") != "python":
            continue
        implementations = item.get("implementations") or {}
        variants = implementations or {"default": {"code": item.get("code") or item.get("solution") or ""}}
        for key, variant in variants.items():
            code = variant["code"] if isinstance(variant, dict) else str(variant)
            catalog_checked += 1
            try:
                ast.parse(code)
            except SyntaxError as exc:
                catalog_failures.append(f"{item['id']}:{key}: {exc}")
            classification = str(variant.get("classification", item.get("classification", "")))
            if classification.startswith("Standalone") and "# Install" not in code:
                catalog_failures.append(f"{item['id']}:{key}: missing install comment")
    summary["syntax_guide_variants_checked"] = catalog_checked
    summary["syntax_guide_variant_failures"] = catalog_failures

    (OUT_DIR / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    undefined_report = [
        {
            "file": e["file"],
            "chapter": e["chapter"],
            "title": e["title"],
            "line": e["line"],
            "undefined": e.get("undefined"),
            "preview": e["code_preview"],
        }
        for e in inventory
        if e.get("undefined")
    ]
    (OUT_DIR / "undefined.json").write_text(json.dumps(undefined_report, indent=2), encoding="utf-8")

    syntax_report = [
        {
            "file": e["file"],
            "chapter": e["chapter"],
            "title": e["title"],
            "line": e["line"],
            "error": e.get("syntax_error"),
            "preview": e["code_preview"],
        }
        for e in inventory
        if e.get("syntax_ok") is False
    ]
    (OUT_DIR / "syntax_errors.json").write_text(json.dumps(syntax_report, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Wrote inventory to {OUT_DIR}")
    print(f"Undefined-name blocks: {len(undefined_report)}")
    print(f"Syntax-error blocks: {len(syntax_report)}")


if __name__ == "__main__":
    sys.exit(main() or 0)
