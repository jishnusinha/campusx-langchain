# DSA with Python labs

Offline examples for the **DSA with Python** module. Default mode never calls a paid API.

## Tested versions

- Python 3.12.9
- numpy 2.2.3
- pydantic 2.12.5

## Setup (PowerShell)

```powershell
cd examples/dsa-with-python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_capstone.py
```

Bash:

```bash
cd examples/dsa-with-python
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_capstone.py
```

From the repository root on Windows PowerShell:

```powershell
cd examples/dsa-with-python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Incomplete learner starters live in `starters/`. Canonical solutions live in `dsa_lab/`. Tests import solutions only.
