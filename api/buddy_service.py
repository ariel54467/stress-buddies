"""The buddy (Phase 3, M9) behind POST /buddy/home and the quiz reactions: the coach, the forgetting model,
BKT and progress tracking, said in the buddy's voice (stressbuddies/persona) and in the user's language.

    greeting    by the user's local time
    headline    the week in one kind sentence (progress tracking)
    check-in    "How's your brain today?" -> a reply + the session length (5-min quick review vs. full quiz)
    plan        the coach's suggestion, rewritten per rule in lines.toml
    nudges      "Psst, you're about to forget op-amps. 2-minute review?" + "62% chance you'll forget it by
                Friday" (forgetting model now and at the horizon)
    wins        praise from real data: 3 in a row, just mastered, remembered after days, scores up, streak
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import pandas as pd

from api.db import MoodCheckin
from api.mood_service import MoodBrain
from api.notes_service import NotesService
from api.services import StudyBrain, as_utc
from stressbuddies.persona import nudges as nudge_mod
from stressbuddies.persona import voice, wins


def pretty(concept_id: str) -> str:
    """"ee2210:op-amp-basics" -> "Op amp basics" for concepts without a stored name."""
    slug = concept_id.split(":", 1)[-1].replace("-", " ").replace("_", " ").strip()
    return slug[:1].upper() + slug[1:] if slug else concept_id


class BuddyService:
    def __init__(self, study: StudyBrain, mood: MoodBrain, notes: NotesService):
        self.study, self.mood, self.notes = study, mood, notes

    def names(self, user_id: str) -> Callable[[str], str]:
        known = self.notes.concept_names(user_id)
        return lambda c: known.get(c) or pretty(c)

    def home(self, user_id: str, lang_choice: str = "auto", name: str = "", energy: int | None = None,
             stress: int | None = None, at: datetime | None = None,
             exam_weights: dict[str, float] | None = None) -> dict:
        at = as_utc(at)
        settings = self.mood.settings(user_id)
        local = voice.local_now(at, settings.timezone)
        lang = voice.resolve_lang(lang_choice)
        seed = f"{user_id}|{local.date().isoformat()}"
        checkin = None if energy is None else (energy, 3 if stress is None else stress)

        coach = self.mood.coach(user_id, at, None, exam_weights or None, None, checkin)
        rec, inputs = coach["recommendation"], coach["inputs"]
        name_of = self.names(user_id)
        events = self.study.user_events(user_id, at)
        mastery = self.study.mastery_from_events(events, user_id)
        progress = self.mood.progress(user_id, at, events, mastery_now=mastery)

        by, is_exam = nudge_mod.horizon(at, settings.timezone, settings.exam_date)
        if len(events):
            recall_now = self.study.recall_table(user_id, at, events=events)
            recall_later = self.study.recall_table(user_id, by, events=events)
        else:
            recall_now = recall_later = pd.DataFrame()
        nudges = nudge_mod.nudges(recall_now, recall_later, by, is_exam, local.date(), settings.timezone, name_of,
                                  lang, seed, threshold=self.study.threshold)
        found = wins.recent_wins(events, mastery, progress, pd.Timestamp(at), name_of, lang, seed)

        done_today, reply = (True if settings.mood_tracking else None), None
        if energy is not None:
            reply = voice.checkin_reply(energy, stress, lang, seed)
        elif settings.mood_tracking:
            latest = self.mood._latest(MoodCheckin, user_id, at)
            done_today = (latest is not None
                          and voice.local_now(latest.timestamp, settings.timezone).date() == local.date())
            if done_today:  # today's stored check-in, said again in the current language
                reply = voice.checkin_reply(latest.energy, latest.stress, lang, seed)
        return {
            "lang": lang,
            "greeting": voice.greeting(local.hour, name, lang, seed),
            "headline": voice.headline(progress, lang),
            "checkin": {"prompt": voice.say("checkin.prompt", lang), "done_today": done_today,
                        "reply": reply,
                        "stored": inputs.get("checkin_stored", False)},
            "plan": {**voice.localize_plan(rec, inputs, lang, name_of),
                     "focus_names": [name_of(c) for c in rec.get("focus", [])],
                     "session": voice.session_plan(rec, energy, lang)},
            "nudges": nudges,
            "wins": [w.to_dict() for w in found],
            "streak_days": progress["streak_days"],
            "exam": {"date": settings.exam_date.isoformat() if settings.exam_date else None,
                     "days": inputs.get("days_until_exam")},
            "inputs": inputs,
        }

    def react(self, user_id: str, concept_id: str, lang: str, seed: str) -> dict:
        """The buddy's line right after one quiz answer (the answer is already logged)."""
        events = self.study.user_events(user_id)
        answers = events[events["concept_id"] == concept_id]
        m = self.study.mastery_from_events(events, user_id, [concept_id])
        prev = float(m["prev_mastery"].iloc[0]) if len(m) else None
        cur = float(m["mastery"].iloc[0]) if len(m) else None
        return wins.reaction(answers, concept_id, prev, cur, self.names(user_id), lang, seed)
