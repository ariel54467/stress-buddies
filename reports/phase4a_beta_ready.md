# Report · Phase 4a: Ready for the class beta (week 14)

**Status: ready, not run.** The plan's Phase 4 starts with *"give it to 5–15 classmates for one course before
an exam"*. That needs real classmates, and I can't do it for you. What I could do is build everything the
beta needs and test it, so starting is one command plus a message to the class. The step-by-step is in
[`docs/beta_guide.md`](../docs/beta_guide.md).

## What was built

| Need | What exists now |
|---|---|
| **Collect feedback** (*helpful? annoying? too casual?*) | Me → **"How's your buddy? 💬"**: helpful 1-5, annoying 1-5, tone (too casual / just right / too formal), a comment. Linked from every quiz summary ("Tell me how I'm doing →"). `POST /feedback`, stored with the buddy's language at the time, deleted with the account. |
| **Consent** | Sign-up has a required checkbox: answers (topic, right/wrong, time) are used to improve this class project's models, and everything can be deleted anytime. |
| **Run it from one computer** | `scripts/beta_server.py` starts the API (on `127.0.0.1` only) and the app (on your Wi-Fi), optionally with a public **https** address through `cloudflared --tunnel`. It **forces sign-in**, **refuses to start without an invite code**, **refuses if the helpline numbers were last checked more than 30 days ago**, warns about a missing Claude key / models / backups, rebuilds the app if needed, waits until the models are loaded, then prints the address to share. |
| **Run the beta day to day** | `scripts/beta_admin.py`: `users` (who's active), `export` (**pseudonymised** CSVs: the answer log in the public datasets' format, feedback, opted-in check-ins; usernames replaced by a salted hash), `reset-password` (a temporary password; the user changes it in **Me → Change password**, new), `delete-user`. |
| **Claude has never run live** | `scripts/check_claude.py`: one command that checks chat in English / 中文 / mixed (citations, language, "not in your notes"), Claude-made questions and Claude grading, and prints every answer so you can judge the tone. It stops politely without a key. |
| **Browser hardening** | `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy` on every page. |
| **Real-size lecture PDFs** | 10-30 MB uploads now work through the app (bug below). Files over 30 MB get "too big" before uploading. |

## What works (evidence)

- **234 Python tests pass**, including:
  - feedback (valid, empty, out of range, someone else's id → 403, deleted with the account);
  - password change (wrong current password → 403; other devices signed out);
  - the admin script (the export contains no usernames, the password reset works, user deletion works);
  - the launcher's safety checks and its `.env` reader;
  - the route walk, now 23 endpoints.
- **E2E in the browser with sign-in required: 14/14 steps, 0 console errors**, including the consent box,
  a **20 MB / 40-page lecture PDF uploaded through the app**, and feedback sent from Me.
- **Launcher smoke test** (really started, on a throw-away database). Through the app's address:
  - `/health` says sign-in is required and an invite code is needed;
  - a request without a token → **401**; signing up without the code → **403**, with it → **201**;
  - the API is **not reachable** on the Wi-Fi address (only the app is);
  - all four security headers are present.

## Bugs found by re-checking, and fixed

1. **PDFs over 10 MB failed through the app** (`fix/upload-size-proxy`). This bug came from M8. Next.js
   holds every request it forwards to the API in memory, 10 MB at most by default, so a 12-30 MB PDF hung
   for 30 s and failed. Real lecture PDFs are often that big. Found by uploading generated 12 / 22 / 34 MB
   PDFs before the beta. Fix: allow 32 MB (the API takes 30 MB), check the size before uploading, and an
   e2e step that uploads 20 MB.
2. **A PDF whose pages all repeat the same lines was rejected as "a scan"** (same branch). The
   header/footer filter removed every line. Now it keeps the text when the filter would leave nothing.
   The unit test fails without the fix.
3. **Launcher** (`fix/p4a-launcher`, plus two found in its first real run before the commit):
   - the relay of the app's log crashed on the "▲" character (Windows' default cp1252 output);
   - it printed the address before the API was ready;
   - a changed `next.config.ts` didn't trigger a rebuild;
   - a comment after a value in `.env` became part of the invite code.

## What does not work yet (and why)

- **The beta itself hasn't happened.** No classmate has used the app. No real feedback, no real logs. Every
  Phase 4 result below is marked "simulation" or "pipeline ready".
- **Claude, the helpline numbers and real phones** still need a human check before inviting anyone (the
  launcher enforces the helplines; the guide lists the rest).
- **One computer is the server.** It has to stay on. There's no hosted deployment (that would need a
  server account and money, which is your call). A named Cloudflare tunnel or a small cloud VM would
  remove the "laptop must stay on" limit.
- **Consent is a checkbox in the app, not a signed form.** If the course or university requires formal
  research consent for using classmates' data in a report, that has to be arranged separately.
