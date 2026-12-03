# Report · Phase 1 upgrade: faster and more accurate ML

**Status: done.** Every change was tried as an experiment first (validation data decides, test data
reports), and everything is re-run end to end: `scripts/train_forgetting.py`, `scripts/train_tracing.py`,
notebooks 02-04, all tests.

## Summary

| | Before | After |
|---|---|---|
| Forgetting model training (`train_forgetting.py`, everything) | 13.3 min | **3.6 min** |
| One HLR fit (10.3M rows, 300 L-BFGS steps) | 290 s | **29 s** (GPU) |
| Forgetting model the API serves: log-loss / AUC | 0.3013 / 0.6497 | **0.3005 / 0.6511** |
| ... AUC for users never seen in training | 0.6262 | **0.6275** |
| BKT when every concept is new (the app's real case): AUC | 0.678 | **0.704** |
| DKT on clean data: AUC | 0.7533 | **0.7548** (+0.004 on average over 3 seeds) |
| `/coach` for a heavy user (2,000 answers, 50 concepts) | 366 ms | **79 ms** |
| `/mastery` / `/next_reviews` / `/progress` (same user) | 59 / 51 / 122 ms | **33 / 37 / 58 ms** |

## 1. Efficiency

**Training.** 74% of the old 13.3-minute run was the half-life regression (HLR) grid: three fits of 300
L-BFGS steps over 10.3M rows, each pass in single-threaded NumPy. The same formulas now run in PyTorch
(float64) on the GPU: each fit drops from 290 s to 29 s, and the whole script to 3.6 min. Without a GPU
it uses PyTorch on all CPU cores; `backend="numpy"` keeps the plain reference code.

| One loss + gradient pass over 10.3M rows | Time |
|---|---|
| NumPy (Phase 1) | 961 ms |
| PyTorch, CPU (20 threads) | 206 ms (4.7x) |
| PyTorch, GPU (RTX 5050) | 74 ms (13x) |

A unit test checks
that both give the same loss and gradient (to 1e-10), and the refitted HLR reproduces the same metrics
(test MAE 0.1271, AUC 0.5374, as before). The per-word gradient uses a sorted cumulative sum instead of
scatter-add, so GPU results are deterministic.

**API.** Profiling one request showed the time going to pandas bookkeeping, not to the models:
building the feature table column by column cost more than the LightGBM prediction itself, and the
coach computed recall and mastery several times. Fixes: feature tables and per-concept state built
with NumPy in one go, BKT updates in plain floats, and the coach reads the user's answers once and
reuses them for recall, mastery, weak spots, progress and behaviour.

| Endpoint (2,000 answers, 50 concepts, SQLite) | Before | After |
|---|---|---|
| `GET /predict_recall` | 52 ms | 42 ms |
| `GET /next_reviews` | 51 ms | 37 ms |
| `GET /mastery` | 59 ms | 33 ms |
| `POST /weak_spots` | 119 ms | 68 ms |
| `POST /log_answer` | 80 ms | 61 ms |
| `GET /progress` (new in 1b) | 122 ms | 58 ms |
| `POST /coach` (new in 1b) | 366 ms | 79 ms |

## 2. Accuracy: forgetting model

Experiments on the full Duolingo data (test = last 10% of time, served "portable" features):

| Variant | Log-loss | AUC | Kept? |
|---|---|---|---|
| Phase 1 model (8 features, every row counts the same) | 0.3013 | 0.6497 | (before) |
| + **answer weights** (rows hold 1-20 answers; weight = answers, exactly what log-loss measures) | 0.3008 | 0.6500 | yes |
| + **recent form**: accuracy over the learner's last 20 / 100 answers | **0.3005** | **0.6511** | **yes (served)** |
| + previous-session result and gap (needs session grouping in the API) | 0.3004 | 0.6516 | no: +0.0001 for extra complexity |
| recent form over the last 1 / 7 *days* instead of answers | 0.3005 | 0.6511 | no: see the bug below |
| learning rate 0.05 instead of 0.1 (twice the trees) | 0.3004 | 0.6519 | no: within noise, slower |

XGBoost (GPU) and the small neural net land on the same numbers again (0.3003 with all features), so
the gain comes from the inputs, not the algorithm. Recent form gets ~17% of the model's split gain.

**Bug found by the tests and fixed.** The first version measured recent form over the last 1 and 7
*days*. An API test then showed predicted recall going **up** between day 7 and day 60: a weak
student's bad answers "expired" from the window, so the model saw an average student. Counting the last
20 / 100 *answers* instead fixes this by design (nothing changes between answers except the time since
the last review, so recall can only fall while you wait) and scores exactly the same.

## 3. Accuracy: knowledge tracing

**BKT for brand-new concepts (served).** The M4 table's 0.714 uses parameters fitted *per concept*.
Our EECS concepts have none, so the API really runs BKT with one default parameter set; scored that way
(every test concept treated as new) it only reaches **0.678**. Two changes:

1. defaults fitted on **all concepts pooled** (still with the conservative slip <= 0.1 bound),
2. a **personal start**: P(know) before the first answer is shifted by the student's accuracy on their
   earlier answers on *other* concepts and by how classmates did on this concept (both smoothed toward
   the average). The two weights (3 and 4) were picked on validation students.

Result: **0.678 → 0.704**, most of the way to the per-concept 0.714, without any per-concept data. The
start is capped at 0.85, so "mastered" (>= 0.95) still needs two right answers on the concept itself
(uncapped it would reach 0.714 but call some concepts "mastered" before a single answer). The old
regression checks still hold: an average student with 7/14 right stays at 0.46, three in a row → 0.98.

**DKT** now also reads how long each past answer took (`response_time`; our own event log has it too)
with a bigger LSTM (128-d embeddings, 256 hidden units, dropout 0.3), picked by validation AUC over three
seeds: test AUC 0.7518 → 0.7557 on average, every seed above every old seed. The saved model (seed 0)
scores 0.7548 vs 0.7533.

## What does not work / caveats (and why)

| Issue | Why | Plan |
|---|---|---|
| Forgetting gains are small (log-loss −0.3%, AUC +0.0014) | forgetting is a weak signal next to answer noise in this data; XGBoost and the MLP hit the same ceiling | the real upgrade is retraining on our own EECS data (Phase 4) |
| The fixed 90% schedule is still "now or never" | the curves are as flat as before: 1/1 right → 37 min, 2/2 → 3 days, 5/5 → 16 days, 10/10 → 226 days, anything with a past mistake → 10 min | the coach now uses the review list as a priority queue with a daily cap (Phase 1b); re-tune on own data |
| The personal start needs classmates for the concept part | with nobody else on a concept, only the student's own record moves the start | improves automatically as classmates use the app |
| DKT gain is small and DKT is still not served | its outputs are tied to ASSISTments' 149 math concepts | retrain on our own log (Phase 4) |
| The full HLR speed-up needs a CUDA GPU | per pass: 13x on the GPU, 4.7x on this laptop's 20 CPU threads; fewer cores = less | fine: HLR is only a baseline and API fallback |
| API timings are on SQLite on this laptop | Postgres adds network round trips | re-measure on the beta server |

## Reproduce

```bash
uv run python scripts/prepare_data.py duolingo      # adds the recent-form columns (~35 s)
uv run python scripts/train_forgetting.py           # ~3.6 min with a GPU
uv run python scripts/train_tracing.py              # ~1.5 min with a GPU
uv run pytest
```
