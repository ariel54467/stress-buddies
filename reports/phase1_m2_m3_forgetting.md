# Report · Phase 1, M2 + M3: Forgetting model (weeks 3-4)

**Status: done; the improved model beats every baseline and is served by the API.**
Notebook: `notebooks/02_forgetting_model.ipynb` · Code: `src/stressbuddies/forgetting/` ·
Run: `uv run python scripts/train_forgetting.py` (~3.6 min with a GPU).
Numbers below include the **Phase 1 upgrade** (answer weights, recent form, GPU HLR); what changed and
why: [phase1_upgrade.md](phase1_upgrade.md).

Goal: predict *P(you still remember this right now)*. Data: Duolingo, **test = the last 10% of time**
(1.29M rows; features use only the past). Main metrics: **log-loss** (honest probabilities) and **AUC**
(ranking). MAE is shown only to compare with the HLR paper: always predicting 100% already gets MAE 0.104.

## Results (test set)

| Model | Features | Log-loss ↓ | AUC ↑ | MAE | AUC, new users |
|---|---|---|---|---|---|
| Always predict the average | - | 0.3154 | 0.500 | 0.174 | 0.500 |
| Global forgetting curve `a·2^(-t/h)` | time only | 0.3148 | 0.534 | 0.169 | 0.545 |
| Leitner system | right − wrong | 1.0674 | 0.545 | 0.235 | 0.554 |
| Pimsleur method | times seen | 4.8450 | 0.519 | 0.445 | 0.535 |
| **HLR, ours (NumPy/PyTorch, paper's loss)** | counts + word | 0.6268 | 0.537 | **0.127** | 0.546 |
| HLR -lex (3 weights, paper's loss) | counts | 0.6674 | 0.534 | 0.119 | 0.545 |
| HLR, ours, log-loss objective | counts + word | 0.5941 | 0.547 | 0.157 | 0.550 |
| LightGBM, Phase 1 version (unweighted) | portable (8) | 0.3013 | 0.650 | 0.167 | 0.626 |
| **LightGBM** (served) | **portable + recent form** | **0.3005** | **0.651** | 0.163 | **0.628** |
| LightGBM | all (+language, part of speech) | 0.3003 | 0.652 | 0.163 | 0.629 |
| XGBoost (GPU), saved as "best full model" | all | 0.3003 | 0.652 | 0.163 | 0.629 |
| Small neural net (GPU) | all | 0.3003 | 0.652 | 0.163 | 0.628 |

(All numbers incl. validation scores and train times: `reports/results/forgetting_results.csv`.)

## What works

- **HLR written from scratch reproduces the paper:** MAE 0.127 vs 0.128 and AUC 0.537 vs 0.538 (Settles & Meeder 2016).
  Unit tests show it recovers known weights from synthetic data. Since the upgrade it runs in PyTorch on the
  GPU (29 s per fit instead of 290 s, same results; a test checks it against the NumPy reference).
- **M3 beats every baseline:** LightGBM log-loss 0.3005 vs 0.3154 for the average (−4.7%), AUC 0.651 vs
  ≤ 0.547 for every M2 model. XGBoost and the MLP land on the same numbers, so the inputs, not the
  algorithm, carry the signal.
- **Trained per answer:** a Duolingo row holds 1-20 answers; rows are weighted by their answer count so
  training minimises exactly the reported per-answer log-loss (0.3013 → 0.3008 on its own).
- **Recent form:** the learner's accuracy over their last 20 and 100 answers (0.3008 → 0.3005, AUC
  0.650 → 0.651). Counted in answers, not days, so predicted recall can never rise while you wait.
- **Duolingo-only features add almost nothing** (0.3003 vs 0.3005), so the API serves the **portable**
  model whose features exist for any course, including EECS.
- **New users:** AUC 0.628 for people never seen in training, still far above every baseline.
- **What the model looks at:** the learner's overall accuracy (37% of split gain), how hard the item is
  for everyone (28%), recent form (17%), the learner's accuracy on this item (9%), time since the last
  review (4%).
- **Common-sense shape rules (monotone constraints):** recall only goes *down* with time and wrong answers,
  only *up* with right answers, learner accuracy (overall and recent) and item easiness. The first version
  only had the time rule, and the trees produced nonsense like "2 of 2 right → review in 1 hour, 1 of 1
  right → in 6 days". Now (typical learner and item): **1/1 right → 37 min, 2/2 → 3 days, 5/5 → 16 days,
  10/10 → 226 days**. Two unit tests guard the rules on the saved model.
- **Scheduler sanity check on 20,000 real test rows:** people who came back *after* the scheduled time
  remembered **84.4%**, before it **92.3%**, and the predictions match both (85.0% / 92.4%).
- Saved: `models/forgetting_lgbm_portable.txt` + `.json` (served), `forgetting_best_full.joblib`
  (joblib as the plan says, ONNX not needed yet), HLR weights.

## What does not work / caveats (and why)

| Issue | Why | Fix / plan |
|---|---|---|
| **HLR's probabilities are bad** (log-loss 0.63, *worse than the average*) although its MAE is the best | 84% of rows are perfect recall, so the observed half-life sits at the 274-day cap; the paper's loss happily pushes predictions onto that flat cap (its 3-weight version even gets a *positive* weight on wrong answers) | added a **log-loss objective**: sensible weights (wrong answers −0.84) and better scores (0.594 / 0.547). Still worse than the average, because `2^(−Δ/h)` forces ~100% recall for short gaps, exactly where Duolingo re-asks words you just missed. A limit of HLR's shape, not a bug. HLR is only the API fallback |
| **The plan's fixed "review below 90%" rule mostly says "now" or "never"** | the Duolingo curves are flat (time is only 4% of the model's decisions; recall falls ~92% → ~87% in a year). On 5,000 real test rows at 90%: **32% due again within 10 min (97% for weaker learners)**, 42% not due within a year. Every threshold from 75% to 95% shows the same split (`results/forgetting_threshold_sensitivity.csv`) | the Phase 1b **coach** already treats the review list as a **priority queue** (lowest recall first) with a **daily cap of 10**; retrain on our own EECS data (Phase 4), where forgetting should be stronger, then re-tune the threshold. A "relative" rule (90% of the just-reviewed level) was tried: "not due within a year" for almost everything, so it is not exposed in the API |
| AUC 0.65 sounds low | forgetting is a small signal next to answer noise; the paper's own best AUC is 0.54 | fine for ranking "what to review first" |
| Trained on **language learners**, not EECS students | the "catch" in the plan | the event log has the same format → retrain in Phase 4 and compare (good CV result) |
| HLR (paper loss) fits stop at 300 L-BFGS steps without "converged" | the loss is flat at the half-life cap | metrics already match the paper; more steps change nothing visible |
