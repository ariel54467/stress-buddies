# Report · Phase 1, M4: Knowledge tracing (week 5)

**Status: done; both models beat the baselines.** Notebook: `notebooks/03_knowledge_tracing.ipynb` ·
Code: `src/stressbuddies/tracing/` · Run: `uv run python scripts/train_tracing.py` (~1.5 min with the GPU).
Numbers below include the **Phase 1 upgrade** (personal start for new concepts, DKT with response
times); details: [phase1_upgrade.md](phase1_upgrade.md).

Goal: estimate how well a student has mastered each concept. Data: ASSISTments 2009. Test = 833 students
never seen in training. Every model is scored on the same 56,678 answers (all test answers except each
student's first).

## Results (test AUC, higher = better)

| Model | **strict data** (1 row per answer) | expanded data (multi-skill rows duplicated) |
|---|---|---|
| Concept average (baseline) | 0.632 | 0.625 |
| PFA, logistic regression (classic baseline) | 0.705 | 0.699 |
| **BKT, ours** (EM from scratch, NumPy), parameters fitted per concept | **0.714** | 0.708 |
| BKT, classic bounds (slip ≤ 0.1) | 0.707 | 0.702 |
| BKT, *every concept new*, same start for everyone (like the Phase 1 API) | 0.678 | 0.684 |
| **BKT, *every concept new*, personal start** (what the API serves) | **0.704** | 0.705 |
| DKT (LSTM), Phase 1 config | 0.753 | 0.824 |
| **DKT, bigger LSTM + response times** (PyTorch, GPU, 13 s) | **0.755** | **0.827** |

Accuracy / RMSE / log-loss are in `reports/results/tracing_results.md`.

## What works

- **BKT from scratch:** unit tests show EM recovers known parameters from simulated students within ±0.03,
  and predictions never use the current or later answers. Fitting 149 concepts takes ~3 s.
- **BKT the way the app really uses it.** EECS concepts have no fitted parameters, so the honest score for
  the app is the "every concept new" row: one default parameter set (fitted on all concepts pooled, slip ≤
  0.1) gives 0.678. The **personal start** sets P(know) before the first answer from the student's
  accuracy on earlier answers on *other* concepts and from how classmates did on the concept (weights
  picked on validation students): **0.704**, close to the per-concept 0.714 without any per-concept data.
- **DKT** beats BKT by 0.04 AUC on clean data. It learns how concepts relate; BKT treats each alone.
  Feeding it how long each past answer took (a bigger LSTM too) adds +0.004 on average over three seeds.
- **The ~0.80+ sanity target is reached (0.827), but only on the expanded data.** That's the setting older
  papers used, where the second copy of a multi-skill answer is "predicted" from the first. BKT and PFA
  can't exploit the copy, so their scores don't move. On clean data DKT gets 0.755, in line with published
  de-duplicated benchmarks (pyKT: 0.754). This is the honest number.
- **Weak-spot detection (bonus):** `score = exam_weight × (1 − mastery × P(recall))`, in
  `tracing/weak_spots.py` and the API's `/weak_spots`.
- Saved: `models/bkt_params.json` (served by the API, incl. the personal-start weights), `models/dkt_assist09.pt`.

## What does not work / caveats (and why)

| Issue | Why | Fix / plan |
|---|---|---|
| EM found **degenerate BKT parameters** (e.g. learn = 0.95: mastery jumped to 96% after a *wrong* answer) | a known BKT identifiability problem | **fixed:** learn capped at 0.3 (guess, slip at 0.3). AUC unchanged (0.7142 → 0.7143). Many concepts still sit on a cap: the data wants high guess/slip |
| BKT **ignores late mistakes** once it reaches ~100% mastery | no forgetting in BKT; every miss is called a slip (see the example student in the notebook) | the API combines BKT with the forgetting model in `/weak_spots`; DKT or BKT+forgetting later |
| **DKT is not served by the API** | its outputs are tied to ASSISTments' 149 math concepts; it can't score EECS concepts it has never seen | retrain on our own logs in Phase 4 |
| With the median ASSISTments parameters, a student with **7 of 14 right was "mastered" (0.975)** in the first API demo | the median slip (0.20) lets BKT excuse wrong answers as slips | **fixed:** new concepts use the conservative slip ≤ 0.1 bound. Average student: 7/14 → 0.46, 1 right → 0.81, **3 in a row → 0.98 (mastered)**. The personal start is capped at 0.85, so even a strong student needs 2 right answers. Regression tests guard both |
| The personal start needs **classmates' answers** for its concept part | with nobody else on a concept, only the student's own record moves the start | improves by itself as classmates use the app |
| Default BKT parameters for EECS concepts still come from **school math** | cold start: we have no EECS data yet | fit per-concept parameters once each concept has ~50+ answers |
