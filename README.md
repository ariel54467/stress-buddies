# Stress Buddies 🧠📚

> A casual AI study friend that reads your lecture notes, quizzes you, and uses ML to predict
> **what you're about to forget** and **which topics you haven't really mastered**.

## The problem

Students cram. They re-read what they already know and forget what they don't notice slipping away:
"I knew op-amps two weeks ago…" A good study partner would notice *before* the exam, quiz you at the
right moment, and tell you what matters most. Flashcard apps schedule reviews, but they don't read your
lecture slides, don't know your exam, and don't talk like a friend.

## Users

Me and my classmates at **NTHU** (EECS courses: circuits, signals, …), studying on phones,
in English, 中文 or a mix.

## The 3 ML models

| # | Model | Question it answers | Status |
|---|---|---|---|
| 1 | **Forgetting model** (study brain) | "What's the chance you still remember op-amps right now / on Friday?" → schedules reviews when recall drops below 90% | ✅ Phase 1: HLR (from scratch) + LightGBM, served by the API |
| 2 | **Knowledge tracing** (study brain) | "Have you *mastered* Laplace transforms, or did you get lucky?" | ✅ Phase 1: BKT (from scratch, served) + DKT (LSTM, offline) |
| 3 | **Mood model** (mood brain) | "Energy low, but scores up 15% this week": motivated / okay / tired / stressed / frustrated from check-ins, chat and study habits | ✅ Phase 1b: fine-tuned multilingual transformer (GoEmotions) + check-ins + study-habit rules |

A **coach** combines both brains with the days left until the exam and suggests what to do next
("10-minute flashcard round, then take a break"). 12 rules, each answer explains itself. Phase 4c adds
a **contextual bandit**: every study tip is logged with its odds, a small share tries another study method
(and says so), and a learned policy may take over once the logs show it clearly works better.
**Progress tracking** gives a weekly score and spots a plateau.

**Chat with your notes + quizzes** (Phase 2):

- Upload a lecture PDF, ask about it in English, 中文 or a mix, and get answers that **cite the page**.
- Get **quiz questions tagged with concepts**. Every answer feeds models 1 and 2, and the quiz puts what
  the forgetting model says is fading first.
- Search uses **Qwen3-Embedding-0.6B**, picked from 13 setups on 126 test questions, with pgvector in
  PostgreSQL.
- Answers and questions come from **Claude** when an API key is set. Without one, the app still works:
  it quotes the notes and makes rule-based questions.

**The app** (Phase 3): Today / Chat / Quiz / Progress on your phone, and a buddy that texts like a friend
in English, 中文 or mixed. *"Psst, you're about to forget op-amps. 2-minute review?"* comes with the reason
(*"54% chance you'll forget it by Monday"*). Praise comes from your real answers (*"You finally nailed
Laplace transforms — 3 in a row 🔥"*). A check-in (*"How's your brain today? 🔋 / 🪫"*) sets the session
length.

## Status

| Phase | Weeks | Status |
|---|---|---|
| 0 · Setup | 1 | ✅ repo, uv env (Python 3.12, PyTorch + CUDA on RTX 5050), layout, reading notes |
| 1 · ML core | 2-6 | ✅ data + EDA, forgetting model, knowledge tracing, FastAPI + Postgres |
| 1 upgrade · faster + more accurate ML | - | ✅ training 13 → 4 min, better served models, API up to 4.6x faster |
| 1b · Mood brain + coach | 7-8 | ✅ mood detection (text + check-in + habits), distress guardrail, progress tracking, coach |
| 2 · Study brain (PDF chat + quizzes) | 9-10 | ✅ PDF → pgvector search (6 embedders compared), answers cite pages, quizzes feed the models (Claude path built, not yet run live: no API key here) |
| 3 · UI & personality | 11-13 | ✅ M8 four screens (Next.js + Tailwind, mobile first) · M9 buddy personality (en / 中文 / mixed) · M10 login, streaks, dark mode, the ML explained on screen ("done when a classmate uses it unaided" needs the beta) |
| 4 · Beta & retrain on our own data | 14+ | 🚧 4a ✅ ready for the class beta ([guide](docs/beta_guide.md)): feedback, consent, launcher, admin tools · 4b ✅ retrain pipeline (`scripts/retrain_own_data.py`; dry run on simulated students) · 4c ✅ bandit coach: tips logged with their odds, opt-in exploration, learned policy behind a gate (`scripts/coach_bandit.py`; dry run: needs ~5,000 tips, not one beta) · the beta itself needs classmates |

Per-part reports (what works, what doesn't, and why): [`reports/`](reports/README.md).

## Results so far

**Forgetting model:** Duolingo data (12.9M reviews), **test = last 10% of time** (no peeking at the future).

| Model | Log-loss ↓ | AUC ↑ | Notes |
|---|---|---|---|
| Always predict the average | 0.3154 | 0.500 | baseline |
| Global forgetting curve | 0.3148 | 0.534 | baseline |
| Half-life regression (ours, NumPy / PyTorch GPU) | 0.6268 | 0.537 | reproduces the paper's MAE 0.127 / AUC 0.537 (paper: 0.128 / 0.538) but over-confident |
| LightGBM, Phase 1 version | 0.3013 | 0.650 | first served model |
| **LightGBM, portable + recent form** (served) | **0.3005** | **0.651** | trained per answer; XGBoost (GPU) and an MLP (GPU) tie with it |

Known issue: these Duolingo-trained curves are flat, so the fixed "review below 90%" rule mostly says
"now" or "not within a year". Details and the plan: [M2/M3 report](reports/phase1_m2_m3_forgetting.md).

**Knowledge tracing:** ASSISTments 2009, test = students never seen in training.

| Model | AUC (clean data) | AUC (duplicated rows, as in early papers) |
|---|---|---|
| PFA baseline | 0.705 | 0.699 |
| **BKT** (ours, EM from scratch), per-concept parameters | **0.714** | 0.708 |
| BKT when every concept is new (the app's case): same start for all | 0.678 | 0.684 |
| **BKT when every concept is new: personal start** (served) | **0.704** | 0.705 |
| **DKT** (bigger LSTM + response times, GPU) | **0.755** | 0.827 |

**Phase 1 upgrade** ([report](reports/phase1_upgrade.md)): forgetting training 13.3 → 3.6 min (HLR on the
GPU), served forgetting model 0.3013 → 0.3005 log-loss, BKT for new concepts 0.678 → 0.704 AUC, and the
API's `/coach` 366 → 79 ms for a user with 2,000 answers.

**Mood from chat text (Phase 1b):** GoEmotions collapsed to 5 states, official test split; plus 60
hand-written study-chat messages (English / 中文 / mixed) as a sanity check.

| Model | Macro-F1 ↑ | Study chat: en / 中文 / mixed |
|---|---|---|
| TF-IDF + logistic regression | 0.626 | 0.76 / 0.40 / 0.40 |
| Fine-tuned DistilBERT (English) | 0.666 | 0.96 / 0.40 / 0.33 |
| **Fine-tuned multilingual MiniLM** (served, 28 ms a message on CPU) | **0.682** | 0.88 / **0.85** / 0.67 |

The coach turns mood + progress + what's fading + days to the exam into one suggestion (e.g. *stressed,
exam in 2 days → 15 minutes of mixed mock questions, then a walk*): [Phase 1b report](reports/phase1b_mood_coach.md).

**Finding the right slide (Phase 2):** 126 questions (English / 中文 / mixed) about 3 sample lectures
(46 pages), share where the top result is a correct page.

| Search | All | 中文 questions | CPU per query |
|---|---|---|---|
| BM25 keywords | 0.611 | 0.500 | <1 ms |
| multilingual-e5-small / e5-base | 0.714 / 0.746 | 0.548 / 0.571 | 8 / 18 ms |
| bge-m3 | 0.849 | 0.762 | 56 ms |
| **Qwen3-Embedding-0.6B** (served) | **0.897** | **0.810** | 102 ms |
| Qwen3 + BM25 (hybrid) | 0.714 | 0.548 | 102 ms |

Keyword search can't match a 中文 question to an English slide, so the hybrid *hurts* strong models.
"Is this in my notes?" keeps 98% of answerable questions and rejects 8 of 12 that the notes don't
cover. The rule-based quiz makes 46 questions over 30 of 36 content pages, and every question passes a
validator: [Phase 2 report](reports/phase2_notes_quiz.md).

Full tables: [`reports/results/`](reports/results/) · charts: [`reports/figures/`](reports/figures/).

## Quick start

Install [uv](https://docs.astral.sh/uv/) first (Windows: `winget install --id=astral-sh.uv -e`), then
**quit and reopen VS Code** (or your terminal app). Terminals opened inside an already-running VS Code
keep the old PATH and say `'uv' is not recognized`.

```bash
# 1. environment (installs Python 3.12 + everything in uv.lock; first run downloads ~2 GB for CUDA torch)
uv sync

# 2. data (~395 MB download, ~1 min preprocessing)
uv run python scripts/download_data.py
uv run python scripts/prepare_data.py

# 3. train (with a GPU: forgetting ~4 min, knowledge tracing ~1.5 min, mood text ~12 min
#    + ~0.8 GB of pretrained transformer downloads on the first run)
uv run python scripts/train_forgetting.py
uv run python scripts/train_tracing.py
uv run python scripts/train_mood.py
uv run python scripts/eval_retrieval.py   # picks the notes search model (~1 min; downloads ~5 GB of candidates)

# optional: Claude for written answers + quiz questions (without it, the API works offline)
# set ANTHROPIC_API_KEY=sk-ant-...        (Windows cmd; `export` on macOS/Linux)

# 4. test
uv run pytest                                              # SQLite
uv run --with pgserver python scripts/test_postgres.py     # same API tests on a real PostgreSQL 16

# 5. run the API, then open http://127.0.0.1:8000/docs
uv run uvicorn api.main:app --reload

# 6. the app (Node.js 20+): http://localhost:3000, or the "Network" address on your phone (same Wi-Fi)
cd app && npm install && npm run dev
```

The API runs even before step 2-3: it falls back to built-in default model weights, keyword rules for
chat mood, and keyword search for notes (`NOTES_EMBEDDER=hashing`, no download).
For PostgreSQL: `docker compose up -d db` and set `DATABASE_URL` (see `.env.example`).
For classmates: set `AUTH_REQUIRED=true` (every request needs a sign-in token) and a `SIGNUP_CODE`
(invite code), and put the app behind HTTPS.

### API in 20 seconds

```bash
curl -X POST localhost:8000/log_answer -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "concept_id": "op-amps", "correct": true, "response_time": 6.5}'
curl "localhost:8000/predict_recall?user_id=student-1&concept_id=op-amps&at=2026-12-04T20:00:00Z"
curl "localhost:8000/next_reviews?user_id=student-1"
curl "localhost:8000/mastery?user_id=student-1"
curl -X POST localhost:8000/weak_spots -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "exam_weights": {"op-amps": 40, "laplace": 30}}'

# Phase 1b: mood (opt-in), progress, coach
curl -X PUT localhost:8000/settings -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "mood_tracking": true, "exam_date": "2026-12-10"}'
curl -X POST localhost:8000/checkin -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "energy": 2, "stress": 4}'
curl -X POST localhost:8000/mood/text -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "text": "後天就要考試了，好緊張"}'
curl "localhost:8000/progress?user_id=student-1"
curl -X POST localhost:8000/coach -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "exam_weights": {"op-amps": 40, "laplace": 30}}'
curl -X DELETE "localhost:8000/mood?user_id=student-1"     # mood data is yours to delete

# Phase 2: upload a lecture PDF -> chat with citations -> quiz (a sample deck is in data/samples/)
curl -F user_id=student-1 -F course=EE2xxx -F "file=@data/samples/opamp.pdf" localhost:8000/documents
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "message": "什麼是虛短路？"}'          # answer + the pages it cites
curl -X POST localhost:8000/documents/1/quiz -H "Content-Type: application/json" -d '{"user_id": "student-1"}'
curl "localhost:8000/quiz/next?user_id=student-1&n=5"            # fading concepts first
curl -X POST localhost:8000/quiz/answer -H "Content-Type: application/json" \
     -d '{"user_id": "student-1", "question_id": 1, "choice": 2, "response_time": 8}'   # -> /log_answer
curl -X DELETE "localhost:8000/documents/1?user_id=student-1"
```

## Project layout

```
api/            FastAPI service: endpoints, database (answer events, mood, documents + pgvector chunks,
                quizzes), SQL schema
app/            the web app (Phase 3): Next.js + Tailwind, screens Today / Chat / Quiz / Progress / Me
                (see app/README.md)
data/           raw + processed datasets (not in git; see data/README.md); samples/ = 3 demo lecture PDFs
models/         trained models (small ones in git; see models/README.md)
notebooks/      01 EDA · 02 forgetting model · 03 knowledge tracing · 04 API demo · 05 mood + coach
                · 06 notes chat + quiz
reports/        per-part reports, results tables, figures
scripts/        download / prepare / train (forgetting, tracing, mood) / eval_retrieval / test_postgres
                / e2e_ui (drives the app in a phone-sized browser) / beta_server, beta_admin, check_claude
                / retrain_own_data, coach_bandit (Phase 4)
docs/           reading notes (HLR, BKT, DKT, FSRS) + beta_guide.md (running the class beta)
src/stressbuddies/
  data/         dataset download + preprocessing (leak-free features, splits)
  forgetting/   baselines, HLR, LightGBM/XGBoost, MLP, scheduler, served-model loader
  tracing/      BKT, PFA, DKT, weak-spot detection
  mood/         mood states, text model, distress guardrail, study-habit rules, fusion
  notes/        PDF parsing, chunking, embeddings, search, cited answers (Claude / offline), quiz
                generation + validation + grading, prompts/, sample lectures + retrieval test set
  retrain.py    Phase 4: retrain on our own answer log + compare with the public models (time split)
  simulation.py a SIMULATED class (known forgetting rule) to dry-run the retraining before the beta
  bandit.py     Phase 4c: the coach's exploration, rewards from the logs, LinUCB, off-policy scoring, the gate
  coach_sim.py  SIMULATED students with a known "which method works when", to dry-run the bandit
  persona/      the buddy (Phase 3): persona.md = Claude's personality (one file), lines.toml = every other
                line in en / 中文 / mixed, praise from real data (wins.py), nudges (nudges.py)
  progress.py   weekly progress score + trend test (plateau / decline)
  coach.py      rule-based coach: method + session length, or a break (the bandit may swap the method)
  events.py     the event-log format shared by the datasets and the API
tests/          258 tests (data, models, mood, coach, bandit, notes, quiz, persona, accounts, API, concurrent
                loading)
```

## Design rules we follow

- **Event log = dataset format** (`user_id, concept_id, timestamp, correct, response_time`), so our own
  data plugs straight into retraining (Phase 4).
- **Split by user and time, never randomly**; every history feature uses only the past.
- **Judge by log-loss and AUC**, not accuracy or MAE (~90% of answers are right, so those are easy to game).
- **Mood brain guardrails (built in Phase 1b, tested):** a study buddy, not a therapist: no diagnoses;
  a separate, conservative distress check stops study tips and shows NTHU counselling and helpline
  contacts (1925 / 1995 / 1980); mood tracking is opt-in, chat text is never stored, `DELETE /mood`
  removes everything. The same check runs first on every notes-chat message.
- **Every answer about your notes cites its page**; a question the notes don't cover gets "I couldn't
  find this", not an invented answer. Uploaded PDFs are kept only as text, and `DELETE /documents/{id}`
  removes them.
- **Your data is yours (Phase 3):** one check on every endpoint makes each request about the signed-in
  user only; passwords are scrypt-hashed and sign-in tokens are stored only as hashes; **Delete my
  account** removes everything. Every number on screen says where it comes from ("38% chance you've
  forgotten it, forgetting model").

## References

- Settles & Meeder (2016). *A Trainable Spaced Repetition Model for Language Learning.* ACL. Data: doi:10.7910/DVN/N8XJME
- Corbett & Anderson (1995). *Knowledge tracing: Modeling the acquisition of procedural knowledge.*
- Piech et al. (2015). *Deep Knowledge Tracing.* NeurIPS.
- Pavlik, Cen & Koedinger (2009). *Performance Factors Analysis.*
- ASSISTments 2009-2010 skill builder data (corrected), Heffernan & Heffernan (2014).
- FSRS algorithm: open-spaced-repetition / fsrs4anki wiki.
- Demszky et al. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL.
- Reimers & Gurevych (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.* EMNLP (the multilingual MiniLM).
- Qwen Team (2025). *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.* Technical report (the served notes search model).
- Chen et al. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.*
- Wang et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report.*
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Li, Chu, Langford & Schapire (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW (LinUCB).
- Li, Chu, Langford & Wang (2011). *Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms.* WSDM.
- Swaminathan & Joachims (2015). *The Self-Normalized Estimator for Counterfactual Learning.* NeurIPS (SNIPS).
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
