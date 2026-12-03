# Report · Phase 1b: Mood brain, progress tracking and the coach (weeks 7-8)

**Status: done.** **Done when** *"given a mood and progress state, the coach returns a method, session
length or break"* → **met**: a test runs every mood × 8 exam distances × 5 progress trends × day/night
(400 combinations) and each returns a method with minutes or a break, plus a reason.

Notebook: `notebooks/05_mood_coach.ipynb` · Code: `src/stressbuddies/mood/`, `progress.py`, `coach.py`,
`api/mood_service.py` · Run: `uv run python scripts/train_mood.py` (~8 min with a GPU).

## M5b · Mood detection

**Three inputs, one reading.** Trust order: a check-in from the last 12 h (energy and stress, 1-5) beats
a chat message from the last 6 h, which beats study-habit rules; otherwise "okay". When a weaker signal
disagrees, the reading says so ("study habits suggest tired: 3 late nights this week").

**Text model.** GoEmotions (58k English Reddit comments, 27 emotions + neutral) collapsed into the plan's
five states; a comment with several emotions gets the one the buddy most needs to notice
(stressed > frustrated > tired > motivated > okay). Results on the official test split (5,427 comments)
and on a 60-message study-chat check (20 each in English, 中文 and mixed, written for this project):

| Model | Accuracy | **Macro-F1** | F1 tired | F1 stressed | Study chat: all / en / 中文 / mixed | Train |
|---|---|---|---|---|---|---|
| Always "okay" | 0.441 | 0.122 | 0.00 | 0.00 | 0.38 / 0.40 / 0.40 / 0.33 | - |
| Keyword rules (en + 中文) | 0.496 | 0.276 | 0.00 | 0.31 | 0.93 / 0.96 / 0.90 / 0.93 (biased, see below) | - |
| TF-IDF + logistic regression | 0.705 | 0.626 | 0.55 | 0.53 | 0.55 / 0.76 / 0.40 / 0.40 | 27 s |
| Fine-tuned DistilBERT (English) | 0.733 | 0.666 | 0.61 | 0.55 | 0.62 / **0.96** / 0.40 / 0.33 | 3.3 min |
| **Fine-tuned multilingual MiniLM (served)** | **0.742** | **0.682** | **0.62** | **0.60** | **0.82** / 0.88 / **0.85** / **0.67** | 3.6 min |

- Macro-F1 (the average over the five states) is the main number: accuracy rewards ignoring the rare
  states, and stressed is only 2% of the data.
- The **served model** is the multilingual MiniLM (Reimers & Gurevych 2020, 118M parameters): best on
  GoEmotions *and* the only model that reads 中文. It was trained on English only and transfers to Chinese
  because its embeddings were aligned across 50+ languages. Analysing a message takes **28 ms on CPU**;
  the server loads the model in the background at start-up, so even the first message is fast (66 ms).
- On the study-chat check the model alone gets 67%; with the **fatigue word list** (*exhausted, 熬夜,
  好累*...; GoEmotions has no "tired" label) it gets 82%.

**Study-habit rules** (from the answer log, in the user's time zone, default Asia/Taipei): late-night
sessions (00:00-05:00, counted once per night), long gaps, slower answers, falling accuracy, wrong-answer
streaks, cramming. The plan's example is a tested rule: *3 late nights + dropping accuracy = tired*.
`train_low_energy_model()` (XGBoost, check-ins as labels) is ready for beta data; a test checks it learns
a planted pattern from synthetic check-ins.

**Guardrails, built and tested.**
- A **separate, conservative distress check**, not the mood model: explicit phrases in English and 中文
  (traditional + simplified) about suicide, self-harm or not wanting to live. An explicit phrase always
  triggers, even as exam hyperbole ("I want to die lol", "累得想死"); idioms that only contain a scary word
  do not ("this exam is killing me", "笑死", "累死了", "想死你了" = "miss you so much"). 19 must-flag and
  15 must-not-flag messages are unit tests; writing them caught a real gap ("hurting myself" was missed).
- On a flag the coach **stops study tips** and answers supportively in the user's language, with
  contacts: NTHU Counseling Center (03-5715131, crisis extensions), 1925 安心專線 (24 h, free), 1995
  生命線, 1980 張老師, 119. A test checks the reply never contains diagnosis words.
- **Mood tracking is opt-in** (`PUT /settings`); check-ins are refused (403) without it. **Chat text is
  never stored**: only the derived state, and only when opted in; the table has no text column.
  **`DELETE /mood`** removes every check-in and signal and switches tracking off.

## M5c · Progress tracking

- **Weekly report** (`GET /progress`): answers, accuracy, study days, BKT mastery gained this week,
  streak, "scores up/down X% this week (60% → 70%)" and a 0-100 score (50 points mastery gain, 25
  consistency, 25 accuracy change; deliberately simple so the UI can explain it).
- **Trend test** (Mann-Kendall, daily accuracy over the last 14 days, days with ≥ 5 answers, p < 0.10):
  improving / declining / steady, and **plateau** = still studying (≥ 3 days a week) with no trend, no
  accuracy change and almost no mastery gain. Tests and the notebook show it separating an improving
  student from a stuck one.

## M5d · Coach

`POST /coach` combines mood, progress trend, forgetting predictions (what's fading), BKT mastery /
weak spots and days until the exam (from the request or the saved exam date) into one suggestion.
Rules are checked in order, first match wins:

| # | When | Suggestion |
|---|---|---|
| 0 | serious distress in the message | no study tips: support message + contacts |
| 1 | 00:00-05:00 and tired | break: sleep |
| 2 | stressed, exam ≤ 2 days (plan's example) | 15 min interleaved mock questions, then a walk |
| 3 | stressed, exam further away | one 25-min Pomodoro on one weak spot, then music |
| 4 | tired, no exam this week (plan's example) | 10-min flashcards on what's fading, then rest |
| 5 | tired, exam this week | 15-min flashcards, then a proper break |
| 6 | frustrated | 20 min worked examples, then a walk |
| 7 | progress plateau or declining | 20-min Feynman explain-back on the stuck concept |
| 8 | exam ≤ 3 days | 45-min interleaved mock exam |
| 9 | 5+ concepts fading | 15-min flashcards, weakest first, max 10 a day |
| 10 | motivated | two 25-min Pomodoros on new / weak material |
| 11 | otherwise | one 25-min Pomodoro: reviews first, then the weakest concept |

Flashcard focus is the **review list as a priority queue** (lowest recall first, capped at 10 a day): the
workaround for the forgetting model's "now or never" 90% threshold. Every answer carries `rule`,
`reasons` and a one-line `message`; the API takes 79 ms for a user with 2,000 answers.

## Evidence

| Check | Result |
|---|---|
| Unit + API tests (`uv run pytest`) | **123 pass** (83 new for Phase 1b + the upgrade) |
| Same API tests on **real PostgreSQL 16** (`uv run --with pgserver python scripts/test_postgres.py`) | **20/20 pass**; `api/sql/schema.sql` builds the same 4 tables |
| End-to-end notebook (`05_mood_coach.ipynb`) | runs top to bottom: opt-in, answers, check-in, chat, `/mood`, `/progress`, `/coach`, distress → support, `DELETE /mood` |
| Lint | `ruff check .` clean |

## What does not work / caveats (and why)

| Issue | Why | Plan |
|---|---|---|
| The text model learned from **Reddit comments**, not students | GoEmotions is the dataset the plan names; no student chat data exists yet | retrain with (opted-in, consented) beta messages in Phase 4 |
| **Mixed 中英 messages are the weakest** (67%) | trained on English only; code-switching like "final 快到了 壓力山大" is rare in its pre-training | add translated / mixed examples, or fine-tune a larger multilingual model |
| "Tired" is a **proxy** | GoEmotions has no fatigue label: learned from sadness-type emotions plus a word list | check-ins and study habits are the main tiredness signals |
| The study-chat check is **small and written by me** | no real student messages yet | the keyword list was written by the same person, so its 0.93 there is not a fair number (on real text it scores 0.28 macro-F1); the fatigue list helps the transformers on the same messages (67% → 82%), which is also optimistic. I moved GoEmotions' *curiosity* from "motivated" to "okay" after seeing questions misread here; that matches the dataset authors' own grouping of curiosity as ambiguous |
| The distress check only sees **explicit** phrases | a phrase list cannot catch indirect hints ("everyone would be better off") | review the list with the NTHU Counseling Center before the beta; add a learned second check later, never replacing the phrase list |
| Support contacts can go stale | phone numbers and extensions change | **re-check before the beta** (last checked 2026-12-01 on counsel.site.nthu.edu.tw and mohw.gov.tw) |
| Coach rules, minutes and score weights are **hand-picked** | no outcome data yet | Phase 4: contextual bandit on what actually lifts mood and scores |
| Behaviour thresholds (3 late nights, -10 points accuracy, 1.3x slower) are untested on real students | no beta data | tune with check-ins; the XGBoost trainer is ready |
| No login: anyone can read anyone's mood by `user_id` | auth is Phase 3 (M10) | **must** exist before mood tracking goes to classmates |
