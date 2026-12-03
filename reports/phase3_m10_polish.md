# Report · Phase 3 M10: Polish + login (week 13), and Phase 3 overall

**Status: done.** Every item on the plan's M10 list is built: login, streaks, dark mode, loading states,
error messages in the buddy's voice, and *"explain the ML in the UI"*. Re-checking after the part found a
**security bug in the new login check**. It was fixed on its own branch with a regression test (below).

Code: `api/auth.py`, `app/src/app/welcome/`, `error.tsx`, `not-found.tsx`, `manifest.ts` · Tests:
`tests/test_api_auth.py` (14 cases) · e2e: `scripts/e2e_ui.py`, now run with `AUTH_REQUIRED=true` like the beta

## What was built

| Plan item | What it does now |
|---|---|
| **Login** | Sign up with a username + password, or log in. Passwords use scrypt from Python's standard library (salted, compared in constant time). Each device gets a random sign-in token; the database keeps only its SHA-256, so a leaked database can't be used to sign in. Tokens last 30 days. **One app-wide check** makes every request about a `user_id` (query string, JSON body or form, repeats included) belong to the signed-in user (403 otherwise). A test walks **all 22 data endpoints** to prove it. `AUTH_REQUIRED=true` for the beta (401 without a token), `SIGNUP_CODE` = a class invite code, 10 wrong passwords in 15 min → 429. Sign out revokes the token. **Delete my account** removes answers, PDFs, mood data, settings, tokens and the account. |
| **Streaks** | 🔥 N in the header on every screen (study days in a row, from progress tracking), the streak tile on Progress, a *"4-day streak 🔥 Don't break the chain!"* win, and the streak in the weekly headline. |
| **Dark mode** | Auto / light / dark on the Me screen, applied before the first paint (no white flash), and remembered. |
| **Loading states** | Grey placeholder shapes for every card, spinners on buttons ("Reading your PDF…", "Writing questions…", "Reading your notes…"). |
| **Error messages in the buddy's voice** | API down: *"I can't reach my brain right now 🧠🔌"*; 429: *"Whoa, too many tries. Take a 15-minute breather ☕"*; session ended: *"Log in again and we're back in business"*; a crashed screen: *"Oops, I dropped my notes 📚💥 … It's not you, it's me"*; 404: *"This page skipped class 🙈"*. English and 中文. |
| **Explain the ML in the UI** | Quiz, before you answer: *"ℹ️ Why this one: Showing this because there's a 38% chance you've forgotten it (forgetting model)"*, or *"Your mastery here is 40%, so it's a weak spot (knowledge tracing)"*, or *"New topic, from p. 3 of your notes"*. After you answer: recall + mastery now, and *"🗓 I'll bring this back Monday"* (the forgetting model's next review). Today: nudges with *"54% chance you'll forget it by Monday"*, and the plan's *Why*. Progress: **"How I know this 🧠"** explains BKT, the LightGBM forgetting model, the 90% rule and the trend test in plain words, including what's weak about them. |

Also: *Add to Home Screen* works (web app manifest + a 🧠 icon), so the app opens full screen on a phone.

## What works (evidence)

- **226 Python tests pass** (212 after M9 + 14 auth test cases; `uv run pytest`). **52 API tests also
  pass on a real PostgreSQL 16**, now including the buddy and auth tests; `schema.sql` builds the same
  11 tables as the API.
- **End-to-end in the browser with `AUTH_REQUIRED=true`: 12/12 steps, 0 console errors.** Sign up → upload →
  check-in → quiz (every question says why; every answer says when it comes back) → 🔥 1 in the header →
  chat → Progress with "How I know this" → Today with nudges and wins → 中文 / mixed → dark mode → 404
  page → **sign out and log in again (data still there)** → **an expired token goes back to the login
  screen with a note** → a wrong password is caught → **an old session without a token goes back to
  login** → **delete the account; the login stops working**.

| Sign up | Quiz: why + when it comes back | Session ended |
|---|---|---|
| ![welcome](figures/ui/01_welcome.png) | ![quiz](figures/ui/04_quiz_feedback.png) | ![expired](figures/ui/12_session_expired.png) |

## Bugs found by re-checking, and fixed (`fix/m10-guard-json-bypass`, merged)

1. **Security: another user's data through an unusual content type.** FastAPI reads a body as JSON when
   it says `application/json` **or** `application/<anything>+json`. The guard only looked inside
   `application/json` bodies. A signed-in user could send `Content-Type: application/vnd.api+json` with
   someone else's `user_id` and log answers into their history. Shown live: **201 instead of 403**.
   Now the guard reads every non-form body as JSON, whatever the header says (more than FastAPI accepts).
   The new test covers 5 content types: it failed for both `+json` types before the fix, and passes now.
2. **An old session without a token** (from before login existed) only showed errors with
   `AUTH_REQUIRED=true`. Now any 401 signs out and goes to the login screen (e2e step).
3. Smaller things: the token check ran a database read inside the async event loop (now in the thread
   pool), and the wrong-password counter could grow forever with random usernames (now pruned).
4. Also found while writing M10, before its commit: the guard first stopped at the **first** `user_id`
   it saw. `?user_id=me` plus `{"user_id": "victim"}` in the body would have passed. It checks every one
   now, and a test covers it.

## Phase 3 "done when": *a classmate uses it without you explaining anything*

**Not proven yet. It needs a real classmate**, which is the first step of Phase 4. What's in place for it:

- a new user is guided step by step (welcome text → sign up → "First, feed me your notes" → upload →
  questions are made automatically → "Start session");
- every screen has an empty state that says what to do next, and every error says what happened in plain
  words;
- every number the app shows explains itself (why this question, why this nudge, how mastery works);
- the e2e test walks the whole path a new user takes, with no setup beyond the servers.

## What does not work yet (and why)

- **No real user has tried it.** Everything above was tested by scripts in Chromium (Edge) at phone size.
  Not yet on a real iPhone (Safari) or Android phone.
- **Claude still hasn't run live** (no API key on this machine): chat answers are quotes, questions are
  rule-made, and the persona's chat tone is untested.
- **No password reset.** Forgetting your password means a new account. For 5-15 classmates the person
  running the server can delete an account by hand; email reset would need an email service.
- **No HTTPS by itself.** Tokens must not cross the internet in plain text. The beta needs the app behind
  HTTPS (a tunnel or a host with TLS). See the deployment notes in Phase 4.
- **Settings in the browser** (theme, language, today's check-in, chat history) don't follow you to
  another phone. Only the account, answers, PDFs, exam date and mood opt-in live on the server.
