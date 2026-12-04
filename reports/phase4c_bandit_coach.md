# Report · Phase 4c: The bandit coach (logging live; learning pipeline dry-run on SIMULATED students)

**Status: the app now logs everything a bandit needs, and the learning pipeline is built and tested. The
learned coach needs far more data than one beta.** The plan: *"replace the rules with a contextual bandit
that learns which suggestion actually lifts each user's mood and scores"*. A bandit can only learn from
logged suggestions and what happened after them. So this part builds that logging into the app, then
tests the learning pipeline on simulated students.

> **The learning results below come from simulated students, not real ones.** I wrote the simulation's
> "which method works when" truth myself. The numbers test the code and show roughly how much data is
> needed. They say nothing about how NTHU students study.

Code: `src/stressbuddies/bandit.py`, `src/stressbuddies/coach_sim.py`, `scripts/coach_bandit.py`, the
`coach_log` table + `MoodBrain.apply_policy` (`api/mood_service.py`) · Tests: `tests/test_bandit.py` (10),
`tests/test_api_bandit.py` (6) + checks added to the account, export and launcher tests · Results:
`results/bandit_simulated*` · Figure: `figures/p4c_bandit_learning.png`

```bash
COACH_EXPLORE=0.2                                          # in .env for the beta: 1 in 5 tips tries another method
uv run python scripts/beta_admin.py export --out data/beta # after the beta: now also writes coach_log.csv
uv run python scripts/coach_bandit.py --beta data/beta     # per-method results + learned policy vs the rules
uv run python scripts/coach_bandit.py --simulate           # this dry run (~5 min)
```

## What was built

**In the app (live now):**

- **Every study tip is logged.** The `coach_log` table stores:
  - the situation the coach saw (mood, days to the exam, progress trend, topics fading, the hour);
  - the rule's method and the method shown;
  - the probability that method had of being shown (its *propensity*).

  The same situation within 2 hours gets the same tip and no new row. Reloading Today doesn't reshuffle
  the plan or flood the log.
- **Exploration (`COACH_EXPLORE`, off by default; 0.2 for the beta).** With that probability, the coach
  suggests a random study method instead of its rule's pick. It keeps the rule's session length, focus
  topics and break. Those depend on the student's situation, not on the method. The buddy says so in the
  student's language:
  - *"Let's try something different today 🧪 15 minutes of flashcards on Laplace transforms. I'm learning
    what works for you."*
  - *"今天換個方法試試看 🧪 …"*

  The reason chip says *"trying a different method, to learn what works for you"*. The sign-up consent and
  the beta guide's invite text now mention the study tips and the experiments.
- **Never explored, never logged:** distress support (rule 0) and "sleep now" after midnight (rule 1).
- **Privacy follows the mood rules:**
  - the mood is stored in the log only for students who opted in to mood tracking;
  - a suggestion shaped by a one-tap check-in from a student who did *not* opt in isn't logged at all;
  - `DELETE /mood` and Delete my account remove the log;
  - the export is pseudonymised like the answers.
- **A learned policy can be served** (`models/coach_bandit.json`; `COACH_POLICY=rules` turns it off).
  It only ever swaps between the five study methods.

**Offline (`scripts/coach_bandit.py`):**

- **Rewards from the logs, with no extra questions to the student:**
  - 0 = no session (at least 3 answers) within 2 hours of the tip;
  - 0.5 = a session;
  - 1.0 = a session at least as accurate as their last 50 answers;
  - +0.25 if their next check-in (within a day) had more energy than the one before the tip (opted-in
    students only). That's the plan's "lifts mood and scores", as far as the logs can show it.
- **The learned policy:** one ridge regression per method on 11 context numbers (the LinUCB model, Li
  et al. 2010). It is cautious: it only overrules the rule when another method's predicted reward, minus
  half its uncertainty, beats the rule's method by 0.05, and that method has at least 20 logged tips.
- **Scoring without running it.** Self-normalised inverse propensity scoring (SNIPS) answers "what would
  this policy have earned?" from the logged tips it agrees with, each weighted by 1 / its propensity. That
  is why every tip is logged with its probability.
- **The gate.** Train on the first 70% of the logs (by time), score on the last 30%. Serve the learned
  policy only if all of these hold:
  - there are at least 1,000 logged tips, at least 150 of them explored;
  - the 95% interval of its gain over the rules is above zero (bootstrap by student);
  - the gain is at least +0.01 reward per tip;
  - the data is real. Never with `--simulate`.

## The simulated students

`coach_sim.py` simulates a class. Each evening (80% of days), a student opens the app. Their situation
is drawn:

- a mood: stressed more often in the 3 days before an exam;
- the days to the next exam: exams on days 10 and 20 of every 21;
- a progress trend, the number of topics fading, and the hour.

Only 60% of students opted in to mood tracking. For the others, the coach sees "okay" and the log has
no mood, as in the app. The **real** `coach.recommend` picks the method. Exploration then swaps it, using
the same code as the API. Whether the student starts a session, and whether it goes well, depends on
their true mood, the situation, the method, and their own taste (random per student).

The made-up truth ("differs") mostly agrees with the rules, with two exceptions:

- motivated students do best with mock exams; the rules say Pomodoros;
- frustrated students do best with quick flashcards; the rules say worked examples.

A second truth ("rules") makes the rules' pick always best. It checks that the gate doesn't serve
anything when there is nothing to gain.

Rules' true reward: **0.475** per tip. Best possible: **0.520** (+0.045). That policy knows every
student's true mood, which no real coach can. So there is not much to win, which is realistic for
swapping between five sensible study methods.

## Results (simulated)

**1. Can the logs score a policy that never ran?** 300 students × 3 weeks, 20% exploration, 5 classes:

| Policy | Estimated from the logs | True (run on fresh students) | Mean error |
|---|---|---|---|
| The rules | 0.483 | 0.475 | 0.012 |
| Always flashcards | 0.507 | 0.492 | 0.017 |
| Always mock exam | 0.436 | 0.413 | 0.047 |
| Always Feynman | 0.389 | 0.391 | 0.021 |
| Best possible (knows the true mood) | 0.526 | 0.520 | 0.024 |

Yes, roughly. The estimates rank the policies correctly, but run 0.01-0.05 high. Part of the reason is
that the reward "better than your last 50 answers" depends on which tips came *before*. That history was
made by the logging policy, not by the policy being scored. The gate uses the *difference* between two
policies on the same logs, so much of this shared error cancels.

**2. How much data does the bandit need?** Truth: "differs". 5 classes per row. *True gain* = the
learned policy minus the rules, run on 200 fresh simulated students.

| Size | Explore | Tips logged | Explored | True gain (mean ± sd) | Gate serves it |
|---|---|---|---|---|---|
| **The beta: 15 students × 3 weeks** | 10% | 246 | 20 | −0.001 ± 0.002 | 0 / 5 |
| | 20% | 246 | 39 | −0.001 ± 0.002 | 0 / 5 |
| | 30% | 246 | 58 | −0.006 ± 0.007 | 0 / 5 |
| 40 students × 6 weeks | 10% | 1,313 | 115 | −0.006 ± 0.011 | 0 / 5 |
| | 20% | 1,313 | 217 | −0.002 ± 0.007 | 0 / 5 |
| | 30% | 1,313 | 323 | +0.000 ± 0.005 | 0 / 5 |
| 100 students × 9 weeks | 10% | 4,944 | 410 | +0.006 ± 0.004 | 0 / 5 |
| | 20% | 4,944 | 793 | +0.010 ± 0.007 | 0 / 5 |
| | 30% | 4,944 | 1,210 | +0.010 ± 0.004 | 1 / 5 |
| 300 students × 9 weeks | 10% | 14,889 | 1,212 | +0.012 ± 0.005 | 2 / 5 |
| | 20% | 14,889 | 2,393 | +0.012 ± 0.006 | 2 / 5 |
| | 30% | 14,889 | 3,626 | +0.012 ± 0.005 | 1 / 5 |

![bandit learning](figures/p4c_bandit_learning.png)

- **One beta is far too little.** With ~250 tips, the cautious policy is about as good as the rules
  (−0.001), and the gate never serves it. Without the caution, it does harm. On separate dev seeds it
  overruled about 55% of the rules' picks and lost about 0.02 at beta size. That's why the caution
  exists (picked on dev seeds 10-12; the table uses seeds 0-4).
- **Real gains start at about 5,000 tips** (100 students × 9 weeks): +0.010, about a quarter of what is
  possible. At 15,000 tips it reaches +0.012. The rest is out of reach for two reasons:
  - 40% of students don't share their mood;
  - per-student taste is invisible, because the policy doesn't know who you are.
- **The gate is careful, not eager.** It served 6 of 60 learned policies, all from the two biggest
  sizes. All six were truly better than the rules (+0.008 to +0.019). With no real gain to find
  ("rules" truth), it served 0 of 20.
- **Exploring costs a little:** −0.004 / −0.009 / −0.013 reward per tip at 10 / 20 / 30%, i.e. about 2%
  of the rules' reward at 20%. In return, 20% learns about as well as 30% at 5,000 tips, and better than
  10%.

**3. Nothing to find:** the "rules" truth, 20% exploration, 5 classes per size:

| Size | True gain of the learned policy | Gate serves it |
|---|---|---|
| The beta: 15 students × 3 weeks | −0.015 | 0 / 5 |
| 40 students × 6 weeks | −0.011 | 0 / 5 |
| 100 students × 9 weeks | −0.004 | 0 / 5 |
| 300 students × 9 weeks | −0.002 | 0 / 5 |

## Bug found by re-checking, and fixed (before the commit)

**The gate let through a meaningless "win".** The first full dry run served one learned policy in the
"rules are best" world (300 students, seed 3). Its estimated gain was +0.0004, with a 95% interval just
above zero. It changed 0.1% of tips; its true effect was −0.0003. The harm was negligible, but a gate
should not switch the coach for a gain nobody would notice. Fix: the gain must also be at least +0.01
reward per tip (~2% of the rules' reward). **This floor was added after seeing that run**, so the
false-alarm row above is not an independent test of it. The gate still served all but one of the
genuinely better policies from the first run (6 of 7; the one dropped had a true gain of +0.0015).

## Bugs found by re-checking after the commit, and fixed (`fix/p4c-past-exam`)

- **A past exam kept the coach in exam mode.** This bug dates from Phase 1b. Once the saved exam date
  had passed, the days to the exam went negative. Every rule reads that as "exam soon", so 11 days after
  the exam the buddy still said *"Exam mode 🔥 A 45-minute mixed mock exam… exam today"*. The screen
  clamps negative days to "today". With 4c, the bandit's log also recorded "exam within 3 days".
  - Why it matters: in a beta run before an exam, every student would have hit this right after the
    exam.
  - Fix: a past exam date counts as no exam. The nudges already worked this way. The exam day itself
    still counts.
- **`COACH_EXPLORE=` (empty) in `.env` crashed the API at start-up**, while the launcher had accepted
  it as 0. Now both read it as 0.
- Known, not fixed: two requests in the same instant (e.g. a double-loaded page) can each log a tip,
  because neither sees the other's row. Both rows keep correct odds, but one tip was never seen. In
  production the Today screen loads once, so this should be rare.

## What works (evidence)

- `tests/test_bandit.py` (10 tests):
  - the context numbers (no mood when tracking is off; missing CSV values);
  - the logged propensity equals the real frequency of each method (20,000 draws);
  - support and sleep are never touched, and the same user and time always get the same draw;
  - LinUCB learns a planted best method but keeps the rule with too little data or too small a gain;
  - the save / load round trip;
  - six hand-made reward cases (no session, too few answers, too late, first session, worse, the energy
    bonus);
  - IPS recovers "always flashcards = 1" from uniform logs;
  - the gate's reasons;
  - the simulation is reproducible, logs like the app and replays the real rules;
  - the script refuses `--simulate --serve`, refuses a too-small real export, and serves when the gate
    allows.
- `tests/test_api_bandit.py` (6 tests, also on PostgreSQL 16):
  - one log row per situation per 2 hours; a new row when the rule changes or later;
  - with exploration, the method changes but the session length stays, the message and reason say so,
    the logged propensity is 0.2, and `/buddy/home` says the same in 中文;
  - distress support and "sleep now" are never explored or logged;
  - the privacy rules: no row for a one-off check-in from a student who didn't opt in; no mood for
    students who didn't opt in; `DELETE /mood` removes the rows;
  - a past exam date is no exam (and the exam day still is); an empty `COACH_EXPLORE` means off.
- Delete my account removes the log; the export writes a pseudonymised `coach_log.csv`. The launcher
  warns when `COACH_EXPLORE` is 0 and refuses a value that isn't a share.
- **258 tests pass** (242 before). The 60 API tests pass on PostgreSQL 16, and `schema.sql` matches the
  new table.

## What does not work yet (and why)

- **No learned coach from one beta.** In this simulation, 15 classmates × 3 weeks gives ~250 tips, and
  real gains needed ~5,000. Real students may differ more between methods than my made-up ones (then
  less data is needed) or less (then more). What a beta *does* give: the per-method table from
  `--beta`, with wide error bars, and logs in the right format for a longer run.
- **The rewards are proxies.**
  - "Started a session within 2 hours" measures doing, not learning.
  - "At least as accurate as usual" is noisy with 5-15 answers.
  - The energy bonus needs two check-ins from an opted-in student.
  - Two tips within 2 hours share the credit for the same session.
- **"Each user" isn't personal yet.** The policy sees the situation, not the person. In the simulation,
  per-student taste is part of the truth and is out of its reach. Per-student features need much more
  data per student.
- **Today's tip changes tomorrow's situation** (what's fading, the trend). A contextual bandit ignores
  that. It's fine for "which method tonight", but not a long-term planner.
- **The served policy is fixed between retrains.** It doesn't update itself after every tip.
  Exploration comes only from `COACH_EXPLORE`, so every logged tip keeps a known probability. That
  keeps later scoring possible, at the cost of learning more slowly than online LinUCB would.
