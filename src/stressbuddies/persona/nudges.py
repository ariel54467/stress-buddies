"""Nudges from the forgetting model (Phase 3, M9): "Psst, you're about to forget op-amps. 2-minute review?"
with the reason in numbers: "62% chance you'll forget it by Friday" (M10's "explain the ML in the UI").

A concept gets a nudge when the forgetting model says it is due now (recall below the threshold) or will be
before the horizon. The horizon is the exam day if the exam is within two weeks, else three days ahead, so
"by Friday" is always a near, concrete day. P(forget by then) = 1 - P(recall at the horizon), from the same
model and the same answer log, just asked about a later time.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from stressbuddies.persona.voice import day_label, pct, say

DEFAULT_HORIZON_DAYS = 3
EXAM_HORIZON_MAX_DAYS = 14
EXAM_HOUR = 9  # recall is asked for the morning of the exam


def horizon(now: datetime, tz: str, exam_date: date | None) -> tuple[datetime, bool]:
    """(when to ask the forgetting model, whether that is the exam)."""
    local = now.astimezone(ZoneInfo(tz))
    if exam_date is not None and 0 <= (exam_date - local.date()).days <= EXAM_HORIZON_MAX_DAYS:
        at = datetime.combine(exam_date, time(EXAM_HOUR), tzinfo=ZoneInfo(tz))
        if at > now:
            return at, True
    return now + timedelta(days=DEFAULT_HORIZON_DAYS), False


def nudges(recall_now: pd.DataFrame, recall_later: pd.DataFrame, by: datetime, is_exam: bool, today: date,
           tz: str, name: Callable[[str], str], lang: str, seed: str, threshold: float = 0.9,
           k: int = 2) -> list[dict]:
    """recall_now / recall_later: StudyBrain.recall_table() now and at `by` (index = concept_id)."""
    if recall_now.empty:
        return []
    later = recall_later["p_recall"] if len(recall_later) else pd.Series(dtype=float)
    out = []
    candidates = recall_now[(recall_now["due"]) | (later.reindex(recall_now.index).fillna(1.0) < threshold)]
    for cid, r in candidates.sort_values("p_recall").head(k).iterrows():
        p_later = float(later.get(cid, r["p_recall"]))
        label = day_label(by.astimezone(ZoneInfo(tz)).date(), today, lang)
        out.append({
            "concept_id": cid, "name": name(cid),
            "message": say("nudge.line", lang, f"{seed}|{cid}", concept=name(cid)),
            "why": say("nudge.why_exam" if is_exam else "nudge.why", lang, pct=pct(1 - p_later), day=label),
            "p_recall_now": float(r["p_recall"]), "p_forget_by": 1 - p_later, "by": by.isoformat(),
            "by_label": label, "by_exam": is_exam,
        })
    return out
