"""Encouragement from real data (Phase 3, M9): "You finally nailed Laplace transforms — 3 in a row 🔥"
instead of generic praise. Every win is computed from the user's own answer log and the BKT state:

    mastered     BKT P(know) crossed 0.95 with the latest answer on the concept
    streak       3+ right in a row on one concept ("finally" if there were wrong answers before the run)
    remembered   right after a gap of 3+ days since the previous answer (the forgetting model's job, done)
    accuracy_up  this week's accuracy at least 10% above last week's (progress tracking)
    study_streak 3+ days in a row with answers

The same rules react to a single quiz answer (reaction()), so praise in the quiz and on Today agree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from stressbuddies.persona.voice import pct, say
from stressbuddies.tracing.bkt import MASTERY_THRESHOLD

STREAK_MIN = 3
STREAK_MILESTONES = {3, 5, 10, 15, 20, 30, 50}  # in a quiz, say it at these run lengths, not after every answer
REMEMBERED_DAYS = 3.0
ACCURACY_UP_PCT = 10.0
STUDY_STREAK_MIN = 3
PRIORITY = {"mastered": 0, "streak": 1, "remembered": 2, "accuracy_up": 3, "study_streak": 4}


@dataclass
class Win:
    kind: str
    message: str
    concept_id: str | None = None
    at: pd.Timestamp | None = None
    n: int | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["at"] = None if self.at is None else self.at.isoformat()
        return d


def _concept_win(cid: str, answers: pd.DataFrame, prev_mastery: float | None, mastery: float | None,
                 name: Callable[[str], str], lang: str, seed: str, milestones_only: bool) -> Win | None:
    """answers: one concept's answers, time order (timestamp, correct). The newest answer decides."""
    correct = answers["correct"].astype(bool).to_numpy()
    if not len(correct) or not correct[-1]:
        return None
    at = pd.Timestamp(answers["timestamp"].iloc[-1])
    concept = name(cid)
    seed = f"{seed}|{cid}"  # two topics with the same win don't get the same sentence
    if mastery is not None and prev_mastery is not None and prev_mastery < MASTERY_THRESHOLD <= mastery:
        return Win("mastered", say("win.mastered", lang, seed, concept=concept), cid, at)
    newest_first = correct[::-1]
    run = len(newest_first) if newest_first.all() else int(np.argmin(newest_first))  # right in a row, ending now
    if run >= STREAK_MIN and (not milestones_only or run in STREAK_MILESTONES):
        key = "win.streak_finally" if run < len(correct) else "win.streak"
        return Win("streak", say(key, lang, seed, concept=concept, n=run), cid, at, run)
    if len(correct) >= 2:
        gap = (pd.Timestamp(answers["timestamp"].iloc[-1]) - pd.Timestamp(answers["timestamp"].iloc[-2]))
        days = gap.total_seconds() / 86400
        if days >= REMEMBERED_DAYS:
            return Win("remembered", say("win.remembered", lang, seed, concept=concept, n=int(days)), cid, at,
                       int(days))
    return None


def reaction(answers: pd.DataFrame, cid: str, prev_mastery: float | None, mastery: float | None,
             name: Callable[[str], str], lang: str, seed: str) -> dict:
    """What the buddy says right after one quiz answer: a win if there is one, else a short right/wrong
    line. answers = this concept's answers up to and including the new one."""
    win = _concept_win(cid, answers, prev_mastery, mastery, name, lang, seed, milestones_only=True)
    if win is not None:
        return {"kind": win.kind, "message": win.message}
    right = bool(answers["correct"].iloc[-1])
    return {"kind": "right" if right else "wrong", "message": say("answer.right" if right else "answer.wrong",
                                                                    lang, seed)}


def recent_wins(events: pd.DataFrame, mastery: pd.DataFrame, progress: dict, now: pd.Timestamp,
                name: Callable[[str], str], lang: str, seed: str, days: float = 3.0, k: int = 3) -> list[Win]:
    """The best few wins of the last `days` days, most important first.
    events: one user's answers in time order (concept_id, timestamp, correct);
    mastery: mastery_from_events() output with `mastery` and `prev_mastery` per concept."""
    out: list[Win] = []
    if len(events):
        t = pd.to_datetime(events["timestamp"], utc=True)
        m = mastery.set_index("concept_id") if len(mastery) else pd.DataFrame()
        recent = events.loc[t >= now - pd.Timedelta(days=days), "concept_id"].unique()
        for cid in recent:
            ans = events[events["concept_id"] == cid]
            prev = float(m.loc[cid, "prev_mastery"]) if cid in m.index else None
            cur = float(m.loc[cid, "mastery"]) if cid in m.index else None
            w = _concept_win(cid, ans, prev, cur, name, lang, seed, milestones_only=False)
            if w is not None:
                out.append(w)
    change = progress.get("accuracy_change_pct")
    if change is not None and change >= ACCURACY_UP_PCT:
        out.append(Win("accuracy_up", say("win.accuracy_up", lang, seed, pct=f"{change:.0f}%",
                                          from_pct=pct(progress["last_week"]["accuracy"]),
                                          to_pct=pct(progress["week"]["accuracy"]))))
    streak = progress.get("streak_days", 0)
    if streak >= STUDY_STREAK_MIN:
        out.append(Win("study_streak", say("win.study_streak", lang, seed, n=streak), n=streak))
    never = pd.Timestamp.min.tz_localize("UTC")
    out.sort(key=lambda w: (PRIORITY[w.kind], -(w.at or never).value))
    return out[:k]
