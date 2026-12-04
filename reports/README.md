# Reports

One report per part: **what was built, what works (with evidence), what does not work and why.**

| Part | Report | Status |
|---|---|---|
| Phase 0 · Setup | [phase0_setup.md](phase0_setup.md) | ✅ done |
| Phase 1 · M1 Data & exploration | [phase1_m1_data.md](phase1_m1_data.md) | ✅ done |
| Phase 1 · M2 + M3 Forgetting model | [phase1_m2_m3_forgetting.md](phase1_m2_m3_forgetting.md) | ✅ done: beats all baselines |
| Phase 1 · M4 Knowledge tracing | [phase1_m4_knowledge_tracing.md](phase1_m4_knowledge_tracing.md) | ✅ done: beats all baselines |
| Phase 1 · M5 API | [phase1_m5_api.md](phase1_m5_api.md) | ✅ done: API verified on Postgres 16 |
| Phase 1 upgrade · faster + more accurate ML | [phase1_upgrade.md](phase1_upgrade.md) | ✅ done: training 13.3 → 3.6 min, better served models, faster API |
| Phase 1b · M5b mood, M5c progress, M5d coach | [phase1b_mood_coach.md](phase1b_mood_coach.md) | ✅ done: "given a mood and progress state, the coach returns a method, session length or break" |
| Phase 2 · M6 chat with your notes, M7 quiz generation | [phase2_notes_quiz.md](phase2_notes_quiz.md) | ✅ done: "upload a lecture PDF → chat with citations → get a quiz" (Claude path built, not yet run live) |
| Phase 3 · M8 core screens | [phase3_m8_screens.md](phase3_m8_screens.md) | ✅ done: Today / Chat / Quiz / Progress (+ Me) in Next.js, mobile first; e2e test in a real browser |
| Phase 3 · M9 buddy personality | [phase3_m9_persona.md](phase3_m9_persona.md) | ✅ done: one persona prompt file, check-in → session length, praise + nudges from the models, en / 中文 / mixed (Claude's tone not yet tried live) |
| Phase 3 · M10 polish + login | [phase3_m10_polish.md](phase3_m10_polish.md) | ✅ done: accounts + one guard on every endpoint, streak, error pages, the ML explained on screen; a security bug found and fixed |
| Phase 4a · beta readiness | [phase4a_beta_ready.md](phase4a_beta_ready.md) | ✅ ready, not run: feedback, consent, launcher with safety checks, admin + export, live Claude check, beta guide; 10-30 MB upload bug fixed |
| Phase 4b · retrain on our own data | [phase4b_retrain.md](phase4b_retrain.md) | ✅ pipeline ready; dry run on SIMULATED students: own-data model beats the Duolingo one in 5/5 classes (real result needs the beta) |
| Phase 4c · bandit coach | [phase4c_bandit_coach.md](phase4c_bandit_coach.md) | ✅ every study tip logged with its odds, opt-in exploration (`COACH_EXPLORE`), rewards from the logs, LinUCB + off-policy scoring + a serving gate; dry run on SIMULATED students: one beta (~250 tips) is far too little, gains start at ~5,000 tips |

**Phase 1 "done when":** *both models beat baselines and are served by FastAPI* → **met.**
**Phase 1b "done when":** *given a mood and progress state, the coach returns a method, session length or
break* → **met** (tested for every mood × exam distance × progress trend).
**Phase 2 "done when":** *upload a lecture PDF → chat with citations → get a quiz* → **met** (API tests on
SQLite and PostgreSQL + pgvector, notebook 06), in offline mode; the Claude mode needs an API key to try.
**Phase 3 "done when":** *a classmate uses it without you explaining anything* → **not proven yet**: the
app guides a new user step by step and the e2e test walks that path (sign up → upload → quiz → chat →
progress), but only a real classmate can confirm it. That is the first step of Phase 4.

## The things to know

1. **Forgetting model:** LightGBM, log-loss 0.3005 vs 0.3154 for the best baseline, AUC 0.651 vs ≤ 0.55.
   Our HLR reproduces the paper (MAE 0.127 vs 0.128) but its probabilities are over-confident.
2. **Knowledge tracing:** BKT 0.714 and DKT 0.755 AUC vs 0.705 for PFA. In the app every concept is new;
   there BKT with the personal start reaches 0.704 (0.678 with one start for everyone).
   DKT's famous "0.80+" (we get 0.827) only appears when duplicated rows leak the answer.
3. **Mood from chat text:** a multilingual MiniLM fine-tuned on GoEmotions beats TF-IDF and an English
   DistilBERT on GoEmotions and is the only model that reads 中文; a separate, conservative phrase check
   (English + 中文) handles serious distress.
4. **Notes search:** Qwen3-Embedding-0.6B finds the right slide first for 90% of 126 English / 中文 /
   mixed questions (keyword search 61%). Adding keyword search to it *hurts* (71%): it can't match a 中文
   question to an English slide. Answers cite pages, and quiz answers flow into models 1 and 2.
5. **Leak-free by design:** Duolingo split by time, ASSISTments by student, all features from the past only.
6. **Biggest open problem:** the plan's fixed "review below 90%" rule. The Duolingo-trained forgetting curves
   are flat, so any threshold mostly says "review now" or "not within a year". The coach therefore uses the
   review list as a priority queue (lowest recall first) with a daily cap of 10.
7. **The catch from the plan is real:** everything is trained on language learners, school math and Reddit
   comments, and the notes search was tested on slides written for this project. The event log already
   matches the dataset format, so Phase 4 retraining is plug-and-play.

## Files

- `results/`: every number in the reports (CSV + Markdown tables), example outputs
- `figures/`: charts used in the notebooks
- `train_forgetting.log`, `train_tracing.log`, `train_mood.log`, `notes_retrieval.log`: logs of the last runs
