# Report · Phase 3 M9: The "buddy" personality (week 12)

**Status: done.** Every item on the plan's M9 list is built: tone, mood check-in → session length, praise
from real data, nudges from the forgetting model, the language toggle, and the persona in one prompt file.
It runs in the app in English, 繁體中文 and mixed. The part still untested is **Claude speaking with the
persona live**: there's still no API key on this machine (more below).

Code: `src/stressbuddies/persona/` (persona.md, lines.toml, voice.py, wins.py, nudges.py), `api/buddy_service.py`
(`POST /buddy/home`) · App: Today, Quiz, Chat, Me · Tests: `tests/test_persona.py`, `tests/test_api_buddy.py`

## What was built, item by item

| Plan item | What it does now | Where |
|---|---|---|
| **Tone**: short, casual, light emoji, exam-stress jokes, always correct | **Claude** gets `persona.md` as the start of its system prompt for chat answers and short-answer grading: texting a friend, 2-6 sentences, ≤2 emoji, jokes never about the student, "correct content first, never guess numbers or formulas", no-therapist boundaries. **Everything else** the buddy says comes from `lines.toml`, written in that voice: *"Exam in 2 days and stress is high. Totally normal 😅 Panic is optional, mock questions are not: 15 minutes on Op-amps, then a walk."* | `persona/persona.md`, `persona/lines.toml` |
| **Mood check-in** → session length | Today asks *"How's your brain today?"* with five batteries (🪫 dead … 🔋 full) and a stress chip (😌 / 😐 / 😰). A dead or low battery gives a **5-minute quick review (3 questions)**; otherwise a **full session** sized from the coach's minutes (about 2 minutes a question). The reply is in the buddy's voice (*"Low battery mode it is 🪫"*). After midnight, a dead battery triggers the coach's sleep rule instead. | `voice.session_plan`, Today |
| **Encouragement from real data** | Computed from your answer log and BKT, never generic: **N in a row** on a topic (*"You finally nailed Summing amplifier — 3 in a row 🔥"*; "finally" only if you missed it before the run), **just mastered** (BKT crossed 95% on this answer), **still remembered after N days**, **scores up X% this week**, **N-day streak**. The same rules react to every quiz answer. A run is praised at 3, 5, 10… in a row, not after every answer. | `persona/wins.py` |
| **Nudges** from the forgetting model | *"Psst, you're about to forget Non-inverting amplifier. 2-minute review?"* + **"ℹ️ Why you're seeing this: 54% chance you'll forget it by Monday"**. P(forget) = 1 − P(recall) from the same LightGBM model, asked about the exam day (if the exam is within 2 weeks) or 3 days ahead. The button opens a 2-question quiz on that topic. | `persona/nudges.py` |
| **Language toggle** (English / 中文 / mixed, matching how you write) | Me → Language: Auto / English / 中文 / Mixed 中英. **Auto** follows the most common language of your last 5 chat messages (the API detects en / zh / mixed), so one 中文 question doesn't flip everything. "Mixed" talks the way NTHU students do: *"Psst，Summing amplifier 快忘光了，來個 2 分鐘 review？"*. Chat answers, quiz reactions, offline answers and the whole Today screen follow it; the app's own labels switch between English and 中文. | `voice.resolve_lang`, `i18n.ts` |
| **Persona in one system prompt file** | `src/stressbuddies/persona/persona.md`. Claude's chat and grading prompts are *persona + the task's rules*. The non-Claude lines are in one data file (`lines.toml`): 76 lines × 3 languages, editable without touching code. | |

Also: the week's headline is kinder and still true. M8 showed *"Scores down 100% this week"*; now it's
*"Tougher week (75% → 21%). Happens to everyone. Shorter sessions help 💪"*.

## What works (evidence)

- **212 Python tests pass** (182 before + 30 new test cases for the persona and the buddy API; 1 old test
  updated for "mixed"). Some of them check the persona itself:
  - **every line exists in all three languages with the same `{placeholders}`**, so a translation can't
    drop a number;
  - **no Simplified characters** in the 中文 / mixed lines (a list of common Simplified-only characters);
  - every coach rule has a buddy line, and its screen text has no English left in 中文;
  - wins: "finally" vs a clean run, mastered beats streak, milestones only, "remembered" needs a 3-day gap;
  - nudges: the exam-day horizon vs 3 days, weakest first, a topic that stays above 90% gets no nudge.
- **End-to-end in the browser: 9/9 steps, 0 console errors.** New user → upload → check-in (dead battery
  → sleep at 4 am / 5-minute review by day) → quiz with buddy reactions → chat in 中文 + English →
  progress → Today with nudges, their "why" and a win → Today in 中文 and in mixed → **auto switches the
  buddy to 中文 after two 中文 chat messages** → dark mode.
- Privacy rules still hold (tested). Without mood tracking, a check-in shapes that plan and is **not
  stored**: the next visit is "okay" again. With tracking on it is stored like `POST /checkin`, and
  `DELETE /mood` deletes it.

| Today (English) | Today (中文) | Today (mixed) | Check-in |
|---|---|---|---|
| ![en](figures/ui/08_today.png) | ![zh](figures/ui/10_today_zh.png) | ![mixed](figures/ui/11_today_mixed.png) | ![checkin](figures/ui/03b_today_checkin.png) |

## Bugs found while re-checking, and fixed

1. **A Review button for a topic with no questions** (an M8 bug, found and fixed during M9). Some topics
   have 0 questions because all of them failed validation. Their Review button opened an empty quiz
   that said *"You've answered everything recently 🎉"*, which was false. Now those topics show
   "📄 reread p. 4", and a one-topic quiz with nothing to ask says so.
2. **English leaking into 中文 / mixed** (`fix/m9-language-leaks`, from the screenshots). The coach's
   reasons ("mood: tired"), method chip ("Flashcards / quick recall") and break chip came straight from
   the English rule engine. The check-in reply also stayed in the language it was made in. Now all of
   them come from `lines.toml`, and the API repeats a stored check-in in the current language. A test
   checks that no coach rule leaves English in 中文.
3. **Test problems, not app problems**, worth recording: the e2e test assumed daytime (a dead battery at
   4 am rightly means "sleep"), assumed a seeded history had wins (it ended in wrong answers, so there
   was honestly nothing to praise), and counted the "Reading your notes…" spinner as a chat message.
   One unit test expected `"zh"` for *"TCP 壅塞控制是怎麼運作的？"*, which is correctly `"mixed"` now
   that mixed is its own language.

## What does not work yet (and why)

- **Claude has never spoken with the persona live.** The prompt is wired in and unit-tested, but with no
  API key here every answer is offline (quotes from the notes, with the buddy's intro line). So the tone
  of real chat answers is untested. → first thing to check once a key is set.
- **The nudge numbers show the flat-curve problem.** *"48% chance you'll forget it by Monday"* while
  recall *now* is 53%: Duolingo-trained curves barely move in 3 days. The numbers are honest, and nudges
  are ordered weakest first, but "by Monday" adds little. Retraining on our own logs (Phase 4) is the fix.
- **Wins need history.** A new user sees none for the first few sessions. That's on purpose (no generic
  praise), but the first day is quieter.
- **The buddy's lines were written by me, not by students.** Whether "Psst, … 快忘光了" lands as friendly
  or cringe is a question for the beta (Phase 4 feedback). They are all in `lines.toml`, easy to change.
- **The name and language settings live in the browser**, not the server. M10's login moves the name into
  the account.
