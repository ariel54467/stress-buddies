# Report · Phase 0: Setup (week 1)

**Status: done.** Goal: repo, environment, folder layout, reading.

## What was built

| Item | Details |
|---|---|
| Git repo | already existed (`origin` → GitHub `stress-buddies`, branch `master`, no commits yet). Added `.gitignore` (data, venv, big models, secrets). **Nothing committed or pushed**: review, then commit yourself. |
| Python environment | **uv 0.13.10** (installed with winget) + uv-managed **CPython 3.12.16**. All dependencies pinned in `uv.lock`; `uv sync` rebuilds the exact same environment. |
| GPU | **PyTorch 2.14.1 + CUDA 13.0**, `torch.cuda.is_available() == True` on the RTX 5050 Laptop GPU (8 GB). RTX 50-series cards need CUDA ≥ 12.8 builds, so `pyproject.toml` pulls torch from the PyTorch cu130 index. |
| Main libraries | numpy, pandas 3.1, pyarrow, scikit-learn 1.9, LightGBM 4.7, XGBoost 3.4 (GPU), FastAPI 0.165, SQLAlchemy 2.1, psycopg 3, matplotlib, Jupyter, pytest |
| Folder layout | `data/` `models/` `api/` `app/` `notebooks/` (from the plan) + `src/stressbuddies/` (the ML library), `scripts/` (runnable steps), `tests/`, `reports/`, `docs/` |
| Config | `.env.example` (DATABASE_URL, threshold, CORS), `docker-compose.yml` (Postgres 16 + pgvector, ready for Phase 2 RAG too) |
| Reading | `docs/reading_notes.md`: HLR, BKT, DKT and FSRS explained in plain words, to check yourself against |
| README | one-page README: problem, users, the 3 ML models, status, results, how to run |

## What works

- `uv sync` → `uv run pytest` → 40 tests pass (see the M5 report).
- The GPU is used for XGBoost, the neural net and DKT.

## What does not work / caveats (and why)

| Issue | Why | What to do |
|---|---|---|
| `'uv' is not recognized` in VS Code's terminal, even in a new terminal tab | winget added uv's folder (`%LOCALAPPDATA%\Microsoft\WinGet\Links`) to the user PATH, but VS Code was already running; every terminal it opens copies VS Code's old PATH | **quit VS Code completely** (File → Exit) and reopen it, once. Quick fix for the current cmd terminal: `set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"` |
| `docker compose` untested | Docker is not installed on this laptop | Postgres was tested another way instead (pgserver, see M5). Install Docker Desktop if you want the compose file |
| Pytest shows 1 deprecation warning (`httpx` with Starlette's TestClient) | Starlette now recommends the `httpx2` package | harmless. Swapping the dev dependency was blocked by the tool's permission check, so it's left for you to decide: `uv remove --dev httpx; uv add --dev httpx2` |
| "Explain HLR, BKT, DKT in your own words" | this criterion is about *you* | read `docs/reading_notes.md`, then try explaining each model without looking |
