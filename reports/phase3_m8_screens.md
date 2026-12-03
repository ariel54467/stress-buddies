# Report · Phase 3 M8: Core screens (week 11)

**Status: done.** The plan asks for *"Next.js + Tailwind, four screens: Chat, Quiz, Today's reviews,
Progress (mastery per topic), mobile-friendly first"*. All four are built and work against the real API,
plus a **Me** screen for notes and settings. The Phase 3 *"done when"* (*a classmate uses it without you
explaining anything*) needs the buddy personality (M9) and login (M10) first, and then a real classmate.

Code: `app/` (Next.js 16.5 + Tailwind 4, ~2,700 lines of TypeScript) · Run: see [`app/README.md`](../app/README.md)
· Check: `scripts/e2e_ui.py` (drives the real app in a phone-sized browser) · Screenshots: `figures/ui/`

## What was built

| Screen | What you see | ML behind it |
|---|---|---|
| **Today** `/` | Greeting + exam countdown, **the coach's plan** ("8 topics are fading. Quick 15-minute flashcard round, weakest first"), its method, length, break, focus topics and *why*, a **Start** button that opens a quiz of the right length; **today's reviews** (weakest first, max 10) with a *"49% chance you still remember it"* meter and a **Review** button per topic; what comes up later this week. New users get one big "upload a lecture PDF" card instead. | coach (rules over mood + progress + forgetting + exam date), forgetting model (LightGBM) |
| **Chat** `/chat` | Ask in English / 中文 / mixed; answers with **[1] page citations**. Tap a citation and the quoted line opens with its page. Filter by PDF. Example questions made from your own topics. If the distress check fires, a support card with NTHU counselling + helplines replaces the answer. | Qwen3 search over pgvector, Claude or offline quoting, distress check |
| **Quiz** `/quiz` | One question at a time, progress bar, **"why this one"** (*review: 62% chance you still remember it* / *weak spot* / *new concept*), big tap targets for multiple choice, a text box for short answers, "I don't know". After each answer: right/wrong, the answer, the explanation, **the page it came from**, and **recall now + mastery** from the two models. Summary at the end. `?concept=` = a one-topic review. | every answer → `/log_answer` → forgetting model + BKT |
| **Progress** `/progress` | Stat tiles: weekly score, 🔥 streak, accuracy this week vs last week. Trend (improving / steady / plateau / slipping) with a plain-words explanation. **Mastery per topic** as a meter list, weakest first, with answers, accuracy and recall now. Topics not started yet. | BKT, progress tracking (Mann-Kendall trend test) |
| **Me** `/me` | Upload PDFs (questions are generated right away) and delete them, exam date, mood tracking opt-in + "delete my mood data", theme (auto/light/dark), language (auto/English/中文/mixed), the models in use. | — |

Design choices:

- **Mobile first.** One column, max 576 px. Bottom tab bar (Today / Chat / Quiz / Progress) above the
  phone's home indicator, big touch targets. On a laptop it is the same column in the middle.
- **One origin.** The browser calls `/api/*` and Next.js forwards it to FastAPI. A phone on the same Wi-Fi
  only needs the Next.js address, and no CORS setup is needed.
- **Charts follow one rule set.** Meters are a single blue scale (a darker fill on a lighter track of the
  same blue), and every status colour comes with a word or icon ("✓ mastered", ▲/▼).
- **Dark mode is in from day one.** A tiny script sets the theme before the first paint, so there is no
  white flash.
- **English + 繁體中文 UI text in one file** (`app/src/lib/i18n.ts`). M9 builds the language toggle on it.
- **Errors sound like the buddy**: *"I can't reach my brain right now 🧠🔌 The API isn't answering"*.
- **Privacy stays as designed.** Chat text lives only in the browser tab (sessionStorage) and is sent with
  the next question as history; the server never stores it.

API additions (small, for the UI): `GET /concepts` (readable topic names; slugs like
`ee-2xxx-electronics:slew-rate` are not for humans) and `GET /quiz/next?concept_id=` (the one-topic review).

## What works (evidence)

- **End-to-end in a real browser** (`scripts/e2e_ui.py`, Microsoft Edge, 390×844 phone viewport, real
  API with Qwen3 search on the GPU, offline answers): sign in → upload 2 PDFs → 5-question quiz → chat
  in English and 中文 with citations → progress → today's reviews → a one-topic review → dark mode
  survives a reload. **7/7 steps, 11-25 s, 0 browser console errors.**
- **182 Python tests pass** (180 before + `/concepts` and the concept filter + the model-loading
  regression test below). `tsc`, `eslint` and `next build` are clean; all 7 routes prerender as static.
- Screenshots of every screen (light + dark): [`figures/ui/`](figures/ui/).

| Today | Quiz feedback | Chat | Progress |
|---|---|---|---|
| ![today](figures/ui/08_today.png) | ![quiz](figures/ui/04_quiz_feedback.png) | ![chat](figures/ui/06_chat.png) | ![progress](figures/ui/07_progress.png) |

(The tab bar appears in the middle of these full-page screenshots because it is pinned to the screen;
on a phone it stays at the bottom.)

## Bugs found by re-checking, and fixed (separate branches, merged)

1. **Every PDF upload crashed on the real server** (`fix/model-loading-race`). This bug was in Phase 2,
   not M8. The e2e test found it on its first run: *"expected mat1 and mat2 to have the same dtype, but
   got: float != Half"*. At start-up the API warms up the chat-mood model and the notes search model in
   two threads. `transformers` changes PyTorch's **process-wide** default number type while it builds a
   model. So the two models got some of each other's layers in the wrong type (float32 layers inside the
   float16 GPU search model, float16 layers inside the mood model), and one thread's import failed
   outright. The API tests missed it because they use the lightweight keyword models.
   **Fix:** one lock around every model load, and an explicit cast to the intended type afterwards. A new
   test loads both models at the same time: it **failed 3/3 before the fix and passes 3/3 after**.
2. **UI review** (`fix/m8-ui-review`). After looking at the screenshots: the chat box hint was cut off on
   a phone, and topics not yet due said "review today". Now it says "later today".

## What does not work yet (and why)

- **No login.** Anyone who types the same name gets the same data. That's fine on one laptop, not for
  classmates. → M10.
- **The buddy doesn't sound like a buddy yet.** Coach and progress lines come from the API in a neutral
  tone, e.g. *"Scores down 100% this week (75% -> 0%)"*. That one is technically right but harsh, and it
  sits next to "just getting started". Offline chat answers start with a formal *"Here's what your notes
  say"*. There's no mood check-in, no praise based on real data, and no nudges yet. → M9.
- **The language setting only switches the UI text.** Chat answers already follow the language you write
  in; the buddy's own lines don't yet. → M9.
- **Reviews arrive in bursts.** This is the same flat-forgetting-curve problem as before. Right after a
  quiz everything shows "all caught up". A few days later many topics fall below 90% together (8 at once
  in the e2e run). The screen shows the 10 weakest, and the coach picks a 15-minute flashcard round, so it
  stays usable, but it is the model's weakness showing. Fix planned for Phase 4: retrain on our own logs.
- **The e2e test fakes history.** It backdates a few answers through `/log_answer` so the review queue has
  something to show. Real fading needs real days.
- **Tested in Chromium (Edge) at phone size only.** Not yet on a real iPhone (Safari) or Android phone.
- **Claude is still not used live** (no API key on this machine). Everything ran in offline mode.
