# Report · Phase 2: Chat with your notes + quiz generation (weeks 9-10)

**Status: done.** **Done when** *"upload a lecture PDF → chat with citations → get a quiz"* → **met.** The
full loop runs through the API in `notebooks/06_notes_quiz.ipynb`. Tests cover it on SQLite and on
PostgreSQL 16 + pgvector (`tests/test_api_notes.py`).

Notebook: `notebooks/06_notes_quiz.ipynb` · Code: `src/stressbuddies/notes/`, `api/notes_service.py` ·
Run: `uv run python scripts/eval_retrieval.py` (~1 min with a GPU; downloads ~5 GB of models the first time).

**One thing to know first:** this machine has no Claude API key. Everything below was built and tested in
**offline mode**: answers quote the notes, and quizzes are made from patterns on the slides. The Claude
path (written answers, Claude-made questions) is implemented and unit-tested against the Anthropic SDK's
own response types, but it has **not been run live yet**.

## M6 · Chat with your notes

**PDF → pages** (PyMuPDF). Text in reading order, plus:

- the slide title (biggest font near the top);
- wrapped lines joined back into one bullet;
- headers and footers that repeat on most pages removed ("Signals and Systems · Lecture 6", page numbers);
- the language of each page (en / zh / mixed);
- pages with no text flagged ("page 15: figure or scan, would need OCR").

The file itself is not stored, only its text.

**Pages → chunks.** One chunk per slide (up to ~380 tokens). Long pages (dense notes) are split into
overlapping windows that keep the title. A chunk never spans two pages, so a citation is always one exact
page.

**Chunks → embeddings → pgvector.** Each chunk is embedded together with the document title. On
PostgreSQL the vectors are a pgvector `vector` column and the search runs in the database:
`ORDER BY embedding <=> query`, cosine distance, an exact scan over the user's chunks. On SQLite, NumPy
does the same.

**Which search finds the right slide?** `scripts/eval_retrieval.py` uses three sample decks written for
this project: 46 pages in English, mixed, and mostly 中文. It asks 126 questions about them (42 topics ×
English / 中文 / mixed, each with its correct page) plus 12 the notes don't answer. The rule, fixed before
the run: best MRR@10, and a query must embed in under 250 ms on CPU (the API runs anywhere).

| Search | Size | Top result correct: all | English q. | 中文 q. | mixed q. | MRR@10 | CPU per query |
|---|---|---|---|---|---|---|---|
| BM25 keywords | - | 0.611 | 0.667 | 0.500 | 0.667 | 0.709 | <1 ms |
| hashed keywords (no model) | - | 0.540 | 0.571 | 0.452 | 0.595 | 0.658 | <1 ms |
| multilingual MiniLM (= mood encoder) | 118M | 0.627 | 0.738 | 0.452 | 0.690 | 0.720 | 8 ms |
| multilingual-e5-small | 118M | 0.714 | 0.857 | 0.548 | 0.738 | 0.772 | 8 ms |
| multilingual-e5-base | 278M | 0.746 | 0.833 | 0.571 | 0.833 | 0.794 | 18 ms |
| bge-m3 | 568M | 0.849 | 0.929 | 0.762 | 0.857 | 0.907 | 56 ms |
| **Qwen3-Embedding-0.6B (served)** | 596M | **0.897** | **0.929** | **0.810** | **0.952** | **0.935** | 102 ms |
| Qwen3 + BM25 (hybrid, RRF) | 596M | 0.714 | 0.810 | 0.548 | 0.786 | 0.805 | 102 ms |

- **Qwen3-Embedding-0.6B is served.** It is best on every question language. A 中文 question finds the
  English slide ("什麼是虛短路？" → op-amps p. 4).
- **Hybrid search hurts strong models** (Qwen3 0.897 → 0.714, bge-m3 0.849 → 0.738). Keyword search
  can't match a 中文 question to an English slide, so its ranking is noise, and rank fusion gives that
  noise equal weight. It only helped the two weakest (MiniLM, hashed keywords). So the served search is
  the embedding alone.
- **The document title** embedded with each page helps a little: 0.881 without it, 0.897 with it.
- **Navigation pages.** Outline and summary slides won 5 of the 13 misses: they name every topic without
  explaining any. They are now ranked 0.05 similarity lower than content pages: 0.921 overall, 中文
  0.810 → 0.881. *This rule came from looking at failures on this same question set, so that number is
  optimistic.* Example of a miss that remains: "Laplace transform 的 ROC 是什麼？" ranks the summary
  slide first. The ROC slide is 4th, so Claude would still see it, and the offline answer skips summary
  pages.

**"Is this in my notes?"** The best page's similarity must reach a threshold calibrated to keep 95% of
answerable questions (0.54 for Qwen3; every model has its own in `models/notes_retrieval.json`). That
rejects **8 of the 12** unanswerable questions; AUC 0.93. The four that pass are close to the course:
the Z-transform (next to Laplace) and quicksort's complexity (next to the hashing complexity slide).

The API adds a **keyword rescue**: a page within 0.1 of the threshold counts if it contains at least half
of the question's own words. "What is a virtual short?" scores only 0.47, yet page 4 literally says
"virtual short". With the rescue, 98.4% of answerable questions are kept (94% before) and the same 8
unanswerable ones are rejected. *Also designed after looking at this set: optimistic.*

**Answers with citations.**

- **With Claude** (when credentials are configured):
  - The top 6 pages go in as `search_result` blocks with citations enabled, one text block per line.
    Claude's citations come back as `search_result_location`, and the API maps them to the document and
    page, plus the quoted line. It never trusts page numbers written in the text.
  - Default model `claude-opus-5-5` at `effort: low` for chat. Server-side **refusal fallbacks** are on
    (`fallbacks="default"`), so a request a safety classifier declines is retried on the recommended
    fallback model instead of failing.
  - Any API error falls back to the offline answer, with a note saying so.
- **Offline**: the 2-3 lines of the best content pages that share the most words with the question, each
  with its page `[n]`. If nothing passes the "in my notes" check, it says so and lists the closest pages.
- **Replies follow the question's language**: 中文 or mixed questions get 中文 framing.
- **The Phase 1b guardrail runs first on every chat message.** Serious distress → no study answer;
  support and counselling contacts instead. If the user opted in to mood tracking, the message's mood is
  stored (never the text).

**Speed** (16-page lecture, served model, SQLite):

| | CPU | GPU (RTX 5050) |
|---|---|---|
| upload (parse + embed) | 0.25-0.37 s per page (16 pages ≈ 5 s) | 14-50 ms per page |
| `/chat` (offline) | 152 ms median | 79 ms median |
| quiz generation (offline), `/quiz/next`, `/quiz/answer` | 35 / 23-39 / 41 ms | about the same |

`NOTES_DEVICE=auto` (the default) uses the GPU when there is one. Loading the model takes 2.6 s on GPU
and 8.5 s on CPU; the server does it in the background at start-up.

## M7 · Quiz generation

**Every question carries a `concept_id`** (`<course>:<concept>`, e.g. `signals:region-of-convergence-roc`):

- Answers go to the answer log under that concept, so the forgetting model and BKT treat it like any
  other concept.
- Classmates who upload the same lecture under the same course name get the same concept ids. That's
  always true offline; with Claude it's usual but not guaranteed, because Claude picks the slugs and only
  sees the same student's other lectures. Shared ids feed the item-difficulty features and BKT's personal
  start.
- A generic slide title like "Definition" gets the lecture's topic (`signals:laplace-transform-definition`),
  so two lectures' "Definition" slides don't merge into one concept.

**With Claude** (`effort: high`, once per lecture):

1. One structured-output call lists the lecture's concepts. It reuses slugs from the student's other
   lectures in the same course.
2. One call per 6 pages writes the questions: multiple choice (4 options, plausible distractors) and
   short answer. `concept_id` is a **JSON-schema enum** of the listed concepts, so Claude can't invent one.

**Offline**: concepts = slide titles. Questions come from patterns on the slides:

- "term: definition" → which term matches this description (multiple choice, distractors from the same
  lecture);
- "x = formula" and "f(t) ↔ F(s)" → fill in the right-hand side (short answer).

On the three decks: **46 questions** (10 multiple choice) covering **30 of 36 content pages**. The
mostly-中文 deck gets fewer (8/12 pages): its bullets are sentences, not "term: definition".

**Every question passes the same validator** before it is stored:

- exactly 4 different options, with the marked one matching the answer;
- a short answer of 1-200 characters that the question doesn't give away;
- a page and concept that exist;
- not a duplicate.

On the decks it dropped 2 rule-made questions whose answer was in the question. Writing the tests caught
two more problems in the rules, both fixed:

- "R2/R1" was graded correct for "1 + R2/R1". Formulas now get no partial credit.
- A formula key was cut at an arrow ("lim s→∞" → "lim s").

**Answers feed the models.** `POST /quiz/answer` grades the answer, then calls **the same handler as
`POST /log_answer`**, and returns:

- the answer key, the explanation, and the page to re-read;
- P(recall) and mastery after this answer.

Grading:

- Multiple choice: by index.
- Short answers by rules: exact after normalising, so `-R2/R1` = `−R2 / R1`, `0.5` = `1/2`, and either
  half of `Time shift 時間平移` counts.
- Claude double-checks short answers the rules mark wrong, when available.

**The review queue** (`GET /quiz/next`), as the plan asks ("review queue = concepts the forgetting model
says are about to fade"):

1. due reviews first, lowest predicted recall first, at most 10 a day (the Phase 1 cap);
2. then weak spots (BKT mastery < 0.6);
3. then concepts never practised, interleaving lectures (mixing topics is the interleaved practice the
   coach recommends);
4. one question per concept per round;
5. questions answered right in the last 30 minutes are not repeated.

In the notebook, a simulated student gets 2 of 6 wrong. A day later those two come first (73% recall),
then the four it got right (88%, below the 90% line), then new concepts. `/next_reviews` and `/mastery`
show the same concepts.

## Evidence

| Check | Result |
|---|---|
| Unit + API tests (`uv run pytest`) | **180 pass** (57 new: PDF parsing, chunking, search, offline and Claude answers with SDK-typed fake responses, quiz rules, validator, grading (rules and Claude), the full API loop, the served model end to end) |
| Same API tests on **PostgreSQL 16.2 + pgvector** (`uv run --with pgserver python scripts/test_postgres.py`) | **30/30 pass**; the vector search runs in Postgres; `api/sql/schema.sql` builds the same 9 tables |
| Retrieval evaluation | `reports/results/notes_retrieval_*.csv`, figures `m6_*.png`, log `reports/notes_retrieval.log` |
| End-to-end notebook (`06_notes_quiz.ipynb`) | upload → chat with citations (English, 中文, mixed, not in notes, distress) → quiz → answers → review queue |
| Lint | `ruff check .` clean |

## What does not work / caveats (and why)

| Issue | Why | Plan |
|---|---|---|
| **The Claude path has not run live** | no API key on this machine. Tests use the SDK's own `BetaMessage` / citation types and check the request (search results, citations, effort, fallbacks), but not Claude's real answers or questions | set `ANTHROPIC_API_KEY`, run the notebook, read a sample of answers and questions before classmates see them. Cost: Opus 5.5 is $4 / $20 per million tokens; quiz generation at high effort is the expensive part (roughly tens of cents to a couple of dollars per 50-page lecture, depending on thinking); `STRESSBUDDIES_LLM_MODEL` can pick a cheaper model |
| The retrieval test set is **small and written by me** (138 questions, 3 decks, 46 clean pages) | no real student questions or real NTHU slides yet | real slides are messier (images, equations, scans). Re-run `eval_retrieval.py` on real decks and questions from the beta |
| Two serving rules (navigation pages, keyword rescue) were **designed after seeing failures on the test set** | there is only one set | their numbers (0.921, 98.4%) are optimistic; check on new questions |
| **中文 questions are the weakest** (0.81-0.88 top-1 vs 0.93-0.95) | most decks are English or mixed, so the model must bridge languages | a bigger model (Qwen3-Embedding-4B) or translating the question; measure first |
| 4 of 12 **near-topic** unanswerable questions pass the "in my notes" check | similarity can't tell "next to the topic" from "the topic" | with Claude, the prompt says to say the notes don't cover it. Offline, the quoted lines would be off-topic |
| **No OCR** | scanned PDFs and text inside images have no text layer | the API says which pages have no text. OCR (e.g. Tesseract) or a vision model later |
| **Math is flat text** | PDF text loses layout: `e^(−st)` comes out as `e−st` from real slides | fine for search; formulas in images are invisible |
| Offline questions are **pattern-based and recall-level** | without an LLM, only "term: definition" and formula lines become questions; 6 of 36 content pages get none | Claude writes understanding questions; offline is the fallback |
| Offline short-answer grading is **strict for formulas** | equivalent but differently written formulas ("(R1 + R2)/R1" vs "1 + R2/R1") are marked wrong | Claude double-checks when available; a symbolic check (SymPy) could come later |
| Offline concepts are one per slide title: **too fine** | slide titles are the only structure without an LLM | Claude groups pages into concepts |
| Upload is **synchronous** | parsing + embedding take ~5 s per 16 pages on CPU | fine on GPU; a background job if CPU-only servers get big uploads |
| Hybrid / keyword search isn't used | it hurt on this set (see above) | course codes or exact formula names may need it in a big library: re-evaluate then |
| No login: `user_id` is trusted | auth is Phase 3 (M10) | must exist before classmates upload notes |
