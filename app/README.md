# app/ (Phase 3: weeks 11-13)

The front end goes here: Next.js + Tailwind (or Streamlit for speed).
Four screens: **Chat**, **Quiz**, **Today's reviews**, **Progress**.

It talks to the ML API in `api/`:

| Screen | Calls |
|---|---|
| Quiz | `POST /log_answer` after every answer |
| Today's reviews | `GET /next_reviews?user_id=...` ("Psst, you're about to forget op-amps") |
| Progress | `GET /mastery?user_id=...` and `POST /weak_spots` |

The API already allows requests from `http://localhost:3000` (Next.js dev server), see `CORS_ORIGINS`.
