# app/ — the Stress Buddies web app (Phase 3)

Next.js 16 (App Router) + Tailwind CSS 4, mobile first. It talks to the ML API in `api/` through
`/api/*`, which `next.config.ts` forwards to `API_URL` (default `http://127.0.0.1:8000`). So a phone on
the same Wi-Fi only needs to reach this server.

## Run it

```bash
# terminal 1: the API (from the repo root)
uv run uvicorn api.main:app --port 8000

# terminal 2: the app
cd app
npm install
npm run dev            # http://localhost:3000 (also printed: a Network URL for your phone)
```

Production: `npm run build && npx next start -p 3000`. Set `API_URL` in `app/.env.local` if the API
runs elsewhere (see `.env.example`).

## Screens

| Screen | Route | Calls |
|---|---|---|
| **Today** | `/` | `POST /coach` (the plan + why), `GET /next_reviews` (today's reviews, weakest first, max 10), `GET /settings` (exam countdown) |
| **Chat** | `/chat` | `POST /chat` (answers cite pages; the distress check runs first), `GET /documents` (filter by PDF) |
| **Quiz** | `/quiz` (`?n=`, `?concept=`) | `GET /quiz/next` (fading topics first), `POST /quiz/answer` (→ `/log_answer` → forgetting model + BKT), `POST /documents/{id}/quiz` |
| **Progress** | `/progress` | `GET /progress` (score, streak, trend), `GET /mastery` (BKT per topic), `GET /next_reviews` (recall now) |
| Me | `/me` | `POST/GET/DELETE /documents`, `PUT /settings` (exam date, mood opt-in), `DELETE /mood`, `GET /health` |
| Welcome | `/welcome` | — |

Topic names come from `GET /concepts`.

## Code map

```
src/app/            routes: (main)/ = the four tabs + Me inside the app shell; welcome/
src/components/     AppShell (header + tab bar + sign-in guard), ui (cards, buttons, meters, stat tiles),
                    UploadCard, SupportCard (distress contacts), ErrorNote (errors in the buddy's voice)
src/lib/            api.ts (typed client), types.ts (API shapes), session.ts, i18n.ts (English / 中文),
                    theme.ts (light / dark / auto, applied before first paint), useApi.ts, format.ts
```

Chat text stays in the browser tab (sessionStorage); the server never stores it.

## Checks

```bash
npx tsc --noEmit && npx eslint && npm run build
# end-to-end in a phone-sized browser (API on :8000, app on :3000), from the repo root:
uv run --with playwright python scripts/e2e_ui.py --shots reports/figures/ui
```
