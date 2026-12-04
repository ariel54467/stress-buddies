# Running the class beta (Phase 4)

The plan: *give it to 5–15 classmates for one course before an exam; after 2–3 weeks of real logs,
retrain the forgetting model on our own data and compare it with the public-dataset version; collect
feedback (helpful? annoying? too casual?).* This page is the step-by-step for that, from one computer.

## 1. Before you invite anyone (once)

| Check | How | Why |
|---|---|---|
| Helpline numbers are right | Call or visit each source in `src/stressbuddies/mood/support_contacts.json` (NTHU Counseling Center, 1925, 1995, 1980), then update `last_checked`. The launcher refuses to start if the check is older than 30 days. | The distress check shows these numbers to someone who may need them. Wrong numbers are the worst bug this app could have. |
| Claude works | Set `ANTHROPIC_API_KEY`, run `uv run python scripts/check_claude.py` and read the answers. | It has never run live on the dev machine. Without a key the app still works, but in offline mode (quotes from the notes, rule-made questions). |
| Phones work | Open the app on one iPhone (Safari) and one Android phone (Chrome) before inviting anyone. | It was tested in Chromium at phone size only. |
| Pick ONE course and its PDFs | Ideally a course where everyone has the same slides, 2-3 weeks before an exam. | Shared concept ids (`<course>:<topic>`) let classmates' answers inform each other's BKT starting point. |

## 2. Configure

Create `.env` in the repo root (never commit it; it's in `.gitignore`):

```bash
SIGNUP_CODE=pick-something-only-your-class-knows
ANTHROPIC_API_KEY=sk-ant-...              # optional, see above
COACH_EXPLORE=0.2                         # 1 in 5 study tips tries another method (Phase 4c, see section 6)
# DATABASE_URL=postgresql+psycopg://...   # optional; the default SQLite file is fine for 15 people
```

`AUTH_REQUIRED=true` is set by the launcher itself.

## 3. Start it

```bash
uv run python scripts/beta_server.py --check     # lists anything missing; starts nothing
uv run python scripts/beta_server.py             # classmates on the same Wi-Fi: http://<your-ip>:3000
uv run python scripts/beta_server.py --tunnel    # anyone, anywhere: a public https:// address
```

- **Same Wi-Fi** (e.g. a study room): share the `http://192.168.x.x:3000` address it prints. Tokens
  travel unencrypted on that network, which is acceptable for a room of classmates but not for the
  internet.
- **Over the internet**: install `cloudflared` (`winget install Cloudflare.cloudflared`) and use
  `--tunnel`. It prints an `https://….trycloudflare.com` address. The address changes each time it
  starts; a named Cloudflare tunnel keeps one stable address.
- The API only listens on `127.0.0.1`. Classmates reach it only through the app.
- The computer must stay on and awake while people use it.

## 4. What to tell classmates (copy, adjust, send)

> Hi! I built a study buddy for [course] and need 5-15 people to try it before the [exam].
> 1. Open [address] on your phone (Share → Add to Home Screen makes it feel like an app).
> 2. Sign up with the invite code **[code]**.
> 3. Upload the lecture PDFs, then do a few short quizzes, 5-10 minutes a day if you can.
> 4. Me → "How's your buddy?" tells me what to fix. Brutal honesty welcome.
>
> What's stored: your answers (topic, right/wrong, time) and the study tips you got, to improve the models
> for my project, and your PDFs' text so you can chat with them. Chats aren't stored. Mood tracking is off
> unless you turn it on. Sometimes the buddy suggests a different study method than usual, to learn which
> one works. Me → Delete my account removes everything, anytime.

## 5. During the beta

| Every day | Every week | When someone forgot their password |
|---|---|---|
| Back up the database: stop the server, copy `stressbuddies.db` (or `pg_dump`). | `uv run python scripts/beta_admin.py users` (who is active?) and `... export --out data/beta` (pseudonymised CSVs; keep the printed salt private). Read `feedback.csv`. | `uv run python scripts/beta_admin.py reset-password <username>` prints a temporary password; they change it in Me → Change password. |

Someone wants out: Me → Delete my account, or `scripts/beta_admin.py delete-user <username> --yes`.

## 6. After 2-3 weeks: retrain on our own data

```bash
uv run python scripts/beta_admin.py export --out data/beta
uv run python scripts/retrain_own_data.py --events data/beta/answer_events.csv
```

It compares the Duolingo-trained forgetting model with one trained on the beta's own answers, on the same
held-out time window (log-loss, AUC). That comparison is the plan's headline Phase 4 result (Phase 4b).

The coach (Phase 4c):

```bash
uv run python scripts/coach_bandit.py --beta data/beta
```

It reports, per study method, how often it was suggested and how often a session followed, and checks
whether a learned policy beats the rules. **Expect "no" after one beta:** in the simulated dry run, 15
students × 3 weeks (~250 suggestions) was far too little; the first real gains appeared at ~5,000
suggestions. Keep the rules and keep logging. `--serve` only switches the coach if the gate finds a clear,
large enough win.

## 7. When it's over

Tell everyone the date the server stops. Export what you need for the report (pseudonymised), then delete
the database file. Nothing else keeps their data.
