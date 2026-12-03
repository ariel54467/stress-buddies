# Report · Phase 1, M1: Data & exploration (week 2)

**Status: done.** Notebook: `notebooks/01_eda.ipynb` · Code: `src/stressbuddies/data/` · Run:
`uv run python scripts/download_data.py` then `uv run python scripts/prepare_data.py` (~30 s).

## What was built

| Dataset | Size | Checks | Output |
|---|---|---|---|
| Duolingo HLR (Harvard Dataverse) | 379 MB gz, **12,854,226 rows**, 115,222 users, 19,279 words, 28 Feb – 12 Mar 2013 | MD5 matches Dataverse | `data/processed/duolingo/{train,val,test}.parquet` |
| ASSISTments 2009 skill builder, *corrected* | **401,756 rows** (same count as the official file) | MD5 pinned in code | `data/processed/assistments/{strict,expanded}/events.parquet` |

- **Event-log format from day one** (as the plan asks): ASSISTments is converted to
  `user_id, concept_id, timestamp, correct, response_time`, exactly the API's `answer_events` table.
- **Leak-free features.** Every "history" number (user's past accuracy, word difficulty) uses only
  events *strictly before* the row's time (`events.prior_counts`, unit-tested).
- **Splits by user and time, never random:**
  - Duolingo **by time**: train = first 80% (10.28M rows), val = next 10%, test = last 10% (1.29M rows each).
    29% of test rows come from users who never appear in training.
  - ASSISTments **by student**: 2,914 train / 416 val / 833 test students, no overlap (asserted in the notebook).
- Multi-skill answers: in the raw file, a problem tagged with 2 skills appears twice with the same answer.
  **strict** mode (default) merges them into one combined concept (283,105 answers, 149 concepts);
  **expanded** mode keeps the copies (338,001 rows, 123 skills) only to compare with papers.

## What the data says (EDA)

- Recall fades **slowly**: ~92% at 10 minutes → ~87% after a year. Rarely-practised words fade a bit faster.
- Gaps under 3 minutes have the **lowest** recall (≈77-86%). That's a selection effect (Duolingo re-asks words
  you just got wrong), not forgetting. Because of this, the tree models get a *monotone constraint* in M3.
- Class balance: 90.5% of individual Duolingo answers are right (average session recall 89.6%; 83.9% of rows are perfect sessions); ASSISTments 65.8%.
  So we judge models by **log-loss and AUC**, not accuracy or MAE.
- Practice is very uneven: a median of 4 answers per (student, concept) and 20 per student, but long tails
  (up to 290 and 1,061). Duolingo words: median 26 rows, max 123,099.

## What does not work / caveats (and why)

| Issue | Why it matters | Plan |
|---|---|---|
| ASSISTments 2009 has **no real timestamps** | only the order of answers is known (`order_id`), so it can't train a *forgetting* model; it's only used for knowledge tracing | fine for M4; our own app logs real times |
| Duolingo covers only **13 days** | "user's past accuracy" starts at zero on day 1 for everyone (older history exists only per word) | the model still works; our own logs won't have this gap |
| Both datasets are **language / school math**, not EECS | the "catch" from the plan: patterns may not transfer | retrain on Stress Buddies logs in Phase 4 (the event format already matches) |
| ASSISTments mirror is plain HTTP (EduData/USTC) | the official site only offers Google Drive links | the file is verified by the official row count and a pinned MD5 |
| Anki / FSRS data and ASSISTments 2012 not downloaded | optional in the plan; not needed yet | add later if we want more data |
