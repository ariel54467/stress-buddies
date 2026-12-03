# Report · Phase 4b: Retraining on our own data (pipeline ready, dry-run on SIMULATED students)

**Status: the pipeline is built and tested; the real result needs the beta.** The plan: *"after 2–3 weeks of
real logs, retrain the forgetting model on your own data and compare with the public-dataset version"*.
There are no real logs yet, so I ran the whole pipeline on a **simulated** class.

> **Every number below comes from simulated students, not real ones.** They are a test of the code, not
> evidence about NTHU students. The simulation's forgetting rule was written by me. The real comparison is
> one command once the beta has run.

Code: `src/stressbuddies/retrain.py`, `src/stressbuddies/simulation.py`, `scripts/retrain_own_data.py` · Tests:
`tests/test_retrain.py` (8) · Results: `results/retrain_simulated*` · Figure: `figures/p4b_simulated_forgetting.png`

```bash
uv run python scripts/beta_admin.py export --out data/beta                        # after the beta
uv run python scripts/retrain_own_data.py --events data/beta/answer_events.csv    # the real comparison
uv run python scripts/retrain_own_data.py --simulate                              # this dry run (3 s)
```

## How the comparison works (same rules as Phase 1)

- **Our answers → forgetting-model rows** with the same `training_rows()` and the same past-only features
  the served model reads (days since the last review, right/wrong history, the student's and the topic's
  accuracy, recent form).
- **Split by time**: train on the first 65% of the beta, pick settings on the next 15%, report on the last
  20%. That is exactly what the app would have had to predict.
- **Five models on the same test answers**:
  - always predict the average;
  - one global forgetting curve;
  - **the served Duolingo LightGBM**, unchanged;
  - **an own-data LightGBM** (same features, small trees, the same "recall only falls with time" rule);
  - **the Duolingo model fine-tuned on our answers** (extra trees fitted to its mistakes).
- **Knowledge tracing**: BKT as served (shared defaults + personal start, scored the way the app does it,
  with each student left out of their own "classmates") vs BKT refitted per topic on our answers.
- **Serving**: `--serve` swaps the own model in (`models/forgetting_lgbm_own.*`; the API prefers it,
  `STRESSBUDDIES_FORGETTING=public` turns that off) **only** for real data, only if it beats the public
  model on **both** the validation and the test window, and only with ≥ 2000 review answers. A model
  trained on simulated students is never served.

## The simulated class

15 students × 21 days and the 36 topics of the three sample lectures. Each topic unlocks with its
lecture. Students study on about 70% of evenings, 8-20 questions a session, about half of them reviews.
Each simulated student's memory follows a **known** rule chosen to look like hard EECS material:

- a topic learned in lecture fades with a half-life of about 2 days;
- each right review makes it last 2.5× longer; a wrong one halves it;
- 4-option guessing gives 25%.

About 1,900 answers and 59% right per class. That is roughly what 15 classmates would produce in three
weeks.

## Results (simulated)

**Forgetting model, test window, 5 simulated classes (seeds 0-4):**

| Model | Log-loss ↓ (mean ± sd) | AUC ↑ (mean ± sd) |
|---|---|---|
| Always predict the average | 0.723 ± 0.026 | 0.500 |
| Global forgetting curve | 0.681 ± 0.023 | 0.603 ± 0.061 |
| Public LightGBM (Duolingo, served now) | 0.630 ± 0.014 | 0.727 ± 0.029 |
| Public + own (fine-tuned) | 0.595 ± 0.018 | **0.761** ± 0.029 |
| **Own LightGBM (our answers only)** | **0.592** ± 0.025 | 0.759 ± 0.025 |

**The own-data model beat the served one in 5 of 5 simulated classes.** The figure shows why. The Duolingo
model's predicted recall stays near 55% whether the last review was 1 day or 2 weeks ago. The simulated
students went from 75% to 38%, and the own-data model follows that.

![forgetting](figures/p4b_simulated_forgetting.png)

**Scheduling: the Phase 1 "now or never" problem** (when is a topic due again right after a test answer?
class seed 0):

| Model | Rule | Due within 1 hour | Median wait |
|---|---|---|---|
| Public (Duolingo) | recall < 90% (the plan's rule) | 100% | 10 min |
| Own data | recall < 90% | 91% | 10 min |
| Public (Duolingo) | lost 10% of it | 0% | **11.5 days** |
| Own data | lost 10% of it | 0% | **1.1 days** |

Two lessons, if real students behave like the simulated ones:

1. **The fixed 90% rule doesn't fit hard material, whatever the model.** A topic is rarely above 90% even
   right after a review, so almost everything is "due now". That's why the coach uses a priority queue
   with a daily cap. The relative rule ("review once you've lost 10% of what you had") is already in the
   scheduler and gives real intervals.
2. **With the relative rule, Duolingo's flat curves wait far too long:** 11.5 days, while the simulated
   truth is about 0.8 days for a typical topic after a review. The own-data model says 1.1 days. This is
   the clearest reason to retrain.

**Knowledge tracing** (class seed 0, 303 test answers):

| BKT | Log-loss ↓ | AUC ↑ |
|---|---|---|
| **As served** (shared defaults + personal start) | **0.704** | **0.701** |
| Refitted per topic on 3 weeks of our answers | 0.791 | 0.687 |

**Don't refit BKT per topic after one beta.** 15 students × a few answers per topic is too little; the
per-topic fits overfit. Keep the served version until there is much more data (or refit one shared set).

## What works (evidence)

- `tests/test_retrain.py` (8 tests):
  - the simulation is reproducible and plausible;
  - the time split never trains on the future;
  - on the simulated class the own model beats the public one, and its recall only falls with time;
  - the relative-rule scheduling difference shows up;
  - the script writes its report and figure;
  - **`--serve` refuses simulated data, refuses too little data, and serves a winner on real-format data,
    which the API's loader then picks up** (and `STRESSBUDDIES_FORGETTING=public` overrides);
  - the BKT comparison leaves each student out of their own classmates.
- 242 tests pass in total.

## Bug found by re-checking, and fixed (`fix/p4b-bkt-leave-one-out`)

To score "BKT as served", the first version gave every student a personal start computed from **all**
training answers as "classmates", including their own. Their answers on a topic then counted twice. The
app excludes the student. Now each student is scored with a classmates table that leaves them out. The
served BKT's AUC went from 0.706 to 0.701 (it had been flattered a little); the conclusion didn't change.

## What does not work yet (and why)

- **No real data.** The headline comparison the plan asks for doesn't exist until the beta runs. The
  simulation only shows that the pipeline works and *what it would detect* if EECS forgetting is steeper
  than Duolingo's. If real classmates forget like Duolingo learners, the public model may win, and the
  pipeline will say so.
- **A beta is small.** About 1,300 review answers per simulated class gave a clear but noisy result
  (sd ≈ 0.02 log-loss across classes). That's why `--serve` needs both windows and ≥ 2000 rows.
- **Mood and the coach aren't retrained yet.** The plan's "train XGBoost to predict low energy from session
  features, using the check-ins as labels" and the contextual-bandit coach need real check-ins and real
  outcomes. Phase 4c logs what the bandit will need.
