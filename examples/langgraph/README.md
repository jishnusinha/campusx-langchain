# LangGraph Engineering labs

Offline teaching labs for chapters 29–60. Default mode never calls a paid API.

## Tested versions

- Python 3.12.9
- langgraph 1.3.6
- langchain 1.7.1
- langchain-core 1.9.6
- langgraph-checkpoint-sqlite 3.2.0

## Setup (PowerShell)

```powershell
cd examples/langgraph
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
python -m pytest
```

Bash:

```bash
cd examples/langgraph
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m pytest
```

## Run a lab

```powershell
python labs/ch30_first_graph.py
python capstone/run_capstone.py
```

## Optional extras

```powershell
python -m pip install -r requirements-optional.txt
streamlit run chat_app/app.py
uvicorn course.api:app --reload
```

Provider examples stay opt-in. Copy `.env.example` to `.env` only if you set `LANGGRAPH_USE_PROVIDER=1` and a real key. GitHub Pages hosts the documentation site only. It cannot run Streamlit, FastAPI, SQLite, or private keys.

SQLite files created by local runs must stay out of Git.
