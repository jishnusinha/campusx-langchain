# LangSmith and advanced agent labs

Offline labs for chapters 61–84. Default commands do not upload traces, call a model provider, or contact a remote MCP server.

## Setup

```powershell
cd examples/langsmith
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
```

The MCP chapter also needs the optional adapter packages that were used for the local integration test:

```powershell
python -m pip install "fastmcp==4.2.11" "langchain[mcp]"
```

Tested on 23 December 2026 with Python 3.12.9, langgraph 1.3.6, langchain 1.7.1, langchain-core 1.9.6, langsmith 0.18.2 and FastMCP 4.2.11.

## Run

```powershell
python -m pytest
python projects/observed_handbook/run.py
python projects/planning_report/run.py
```

Optional local UI, after installing Streamlit from `requirements-optional.txt`:

```powershell
streamlit run app_ui.py
```

The default pytest suite does not launch Streamlit.

Copy `.env.example` only for an explicit opt-in experiment. `LANGSMITH_TRACING` stays `false` for the default suite. `LANGSMITH_DEMO_UPLOAD=1` is required before any remote trace or dataset write. `langchain.mcp.MCPAdapter` is beta.

Optional PostgreSQL uses `compose.yaml` and is not part of the default test run. GitHub Pages hosts the lessons only; it cannot run these Python services.
