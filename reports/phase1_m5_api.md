# Report · Phase 1, M5: Package the ML as an API (week 6)

**Status: done.** Code: `api/` · Demo: `notebooks/04_api_demo.ipynb` · Tests: `tests/`

Run it: `uv run uvicorn api.main:app --reload`, then open <http://127.0.0.1:8000/docs> (interactive docs).

## What was built

| Endpoint | What it does | Model |
|---|---|---|
| `POST /log_answer` | stores one answer (`user_id, concept_id, correct, response_time, timestamp`) and returns recall, mastery and the next review time for that concept | both |
| `GET /predict_recall?user_id&concept_id[&at]` | P(still remember) at any moment + next review time | forgetting (LightGBM, portable) |
| `GET /next_reviews?user_id[&at&horizon_days&limit]` | review queue sorted by due time, with a `due` flag | forgetting + scheduler |
| `GET /mastery?user_id[&concept_id]` | BKT P(knows it) per concept, `mastered` = ≥ 0.95; new concepts start from the personal start (`params: personal`) | BKT |
| `POST /weak_spots` | low mastery × high exam weight, most urgent first | both |
| `GET /health` | which models and database are in use | - |

- **Database:** one `answer_events` table in the same shape as the datasets (`api/db.py`, `api/sql/schema.sql`).
  PostgreSQL in production (`DATABASE_URL=postgresql+psycopg://...`), SQLite file by default for local dev.
  Times are always stored and returned in UTC.
- **Same features online and offline:** the API computes the forgetting features with
  `stressbuddies.events.concept_state`, and Phase 4 retraining will use `events.training_rows` on the same
  table. A unit test checks both give identical numbers.
- **Model loading with fallbacks:** LightGBM portable → 3-weight HLR → built-in defaults, so the API also
  starts on a fresh clone with no trained models.
- **CORS** open for `http://localhost:3000` (Next.js dev server, Phase 3).

## What works (evidence)

| Check | Result |
|---|---|
| Unit + API tests (`uv run pytest`) | **all pass** (40 tests at M5; 123 after the Phase 1 upgrade and Phase 1b) |
| API tests against a **real PostgreSQL 16** (`uv run --with pgserver python scripts/test_postgres.py`) | **10/10 pass** (20/20 with the Phase 1b endpoints); table types correct (`bigint, varchar, timestamptz, boolean, double precision`); `schema.sql` builds the identical table |
| End-to-end notebook: real `uvicorn` server + HTTP calls for a simulated student | runs top to bottom; e.g. Laplace (7/14 right) mastery 0.47 → top weak spot (even though a strong record elsewhere gave it a 0.81 start); KCL (5/5) and op-amps (8/9) mastered |
| Input validation | missing/empty fields or negative response time → HTTP 422 with a clear message |
| Interactive docs | `/docs` and `/openapi.json` render (tested) |

Bug found by the demo and fixed: with the first BKT defaults a student with **7 of 14 right was "mastered"
(0.975)**. New concepts now get conservative defaults plus a capped personal start (see the M4 report), giving 0.47.

## What does not work / caveats (and why)

| Issue | Why | Plan |
|---|---|---|
| **Review times are "now or never"**: in the demo, a student with ~70% right answers has *every* concept due 10 minutes after each review | the plan's literal rule (review when recall < 90%) + flat Duolingo-trained curves (details and numbers in the M2/M3 report) | Phase 3: use `/next_reviews` as a priority queue (lowest `p_recall_now` first) with a daily cap; Phase 4: retrain on our own data, then re-tune `RECALL_THRESHOLD` |
| No login / auth: anyone can read anyone's data by `user_id` | auth is Phase 3 (M10) | add auth before giving it to classmates |
| No "delete my data" endpoint | not in the M5 list | add before the beta (privacy; required for mood data anyway) |
| Each request recomputes the user's whole state from their events | simple and correct; after the Phase 1 upgrade a user with 2,000 answers on 50 concepts gets `/next_reviews` in 37 ms, `/mastery` in 33 ms, `/coach` in 79 ms (SQLite, this laptop) | add caching only if it gets slow |
| Predictions for EECS concepts are **cold-start guesses** | models learned from Duolingo words and school math | the "catch" in the plan → retrain in Phase 4 |
| `docker compose` not run | Docker isn't installed | Postgres verified with `pgserver` instead (same Postgres 16) |
