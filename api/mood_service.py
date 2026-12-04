"""Mood brain + progress + coach behind the Phase 1b endpoints.

Privacy rules (from the plan's guardrails):
  * mood tracking is OPT-IN (user_settings.mood_tracking); without it nothing mood-related is stored
    and GET /mood says tracking is off
  * chat text is analysed and thrown away: only the derived state is stored (opted-in users only)
  * the distress check runs on every analysed message, opted in or not (it stores nothing)
  * DELETE /mood removes every check-in and mood signal of the user and switches tracking off
  * the coach's study suggestions are logged for the bandit (Phase 4c) with the mood only for opted-in
    users; a suggestion shaped by a check-in that was NOT stored isn't logged at all; DELETE /mood removes
    the log too
"""

from __future__ import annotations

import threading
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, select

from api.db import CoachLog, Database, MoodCheckin, MoodSignal, UserSettings
from api.services import StudyBrain, as_utc, utcnow
from stressbuddies.bandit import SESSION_WINDOW, STUDY_RULES, CoachPolicy, Decision, context_vector
from stressbuddies.coach import CoachInput, recommend, switch_method
from stressbuddies.mood.behaviour import DEFAULT_TZ, read_behaviour
from stressbuddies.mood.fusion import fuse
from stressbuddies.mood.safety import support_response
from stressbuddies.mood.states import checkin_state
from stressbuddies.mood.text_model import analyze_text, available_mood_model, load_mood_model
from stressbuddies.progress import weekly_progress
from stressbuddies.tracing.weak_spots import weak_spots


class MoodBrain:
    def __init__(self, db: Database, models_dir: Path, study: StudyBrain, text_device: str = "cpu",
                 text_model_kind: str = "auto", policy: CoachPolicy | None = None):
        self.db, self.models_dir, self.study, self.text_device = db, Path(models_dir), study, text_device
        self.policy = policy or CoachPolicy()  # Phase 4c: rules (+ exploration) or the learned bandit
        self.text_model_kind = text_model_kind
        self._text_model = None  # loaded on first use (a transformer takes ~6 s on CPU)
        self._text_lock = threading.Lock()

    @property
    def text_model(self):
        with self._text_lock:  # a request during the background warm-up waits instead of loading twice
            if self._text_model is None:
                self._text_model = load_mood_model(self.models_dir, device=self.text_device,
                                                   kind=self.text_model_kind)
            return self._text_model

    def warm_up(self) -> threading.Thread:
        """Load the text model in the background so the first chat message isn't slow."""
        t = threading.Thread(target=lambda: self.text_model, name="mood-model-warm-up", daemon=True)
        t.start()
        return t

    @property
    def text_model_name(self) -> str:
        return available_mood_model(self.models_dir, self.text_model_kind)

    # ----- settings / consent -----------------------------------------------------------------
    def settings(self, user_id: str) -> UserSettings:
        with self.db.Session() as s:
            row = s.get(UserSettings, user_id)
        return row or UserSettings(user_id=user_id, mood_tracking=False, timezone=DEFAULT_TZ, exam_date=None,
                                   updated_at=utcnow())

    def update_settings(self, user_id: str, mood_tracking: bool | None, timezone: str | None,
                        exam_date: date | None, clear_exam_date: bool = False) -> UserSettings:
        with self.db.Session.begin() as s:
            row = s.get(UserSettings, user_id) or UserSettings(user_id=user_id, mood_tracking=False,
                                                               timezone=DEFAULT_TZ)
            if mood_tracking is not None:
                row.mood_tracking = mood_tracking
            if timezone is not None:
                row.timezone = timezone
            if exam_date is not None or clear_exam_date:
                row.exam_date = exam_date
            row.updated_at = utcnow()
            s.add(row)
        return self.settings(user_id)

    # ----- inputs -------------------------------------------------------------------------------
    def add_checkin(self, user_id: str, energy: int, stress: int, timestamp: datetime | None) -> MoodCheckin:
        row = MoodCheckin(user_id=user_id, energy=energy, stress=stress, timestamp=as_utc(timestamp))
        with self.db.Session.begin() as s:
            s.add(row)
        return row

    def analyze_message(self, user_id: str, text: str, timestamp: datetime | None) -> dict:
        result = analyze_text(text, self.text_model)
        result["confidence"] = result["probabilities"][result["state"]]
        result["support"] = support_response(text) if result["distress"] else None
        result["stored"] = False
        if self.settings(user_id).mood_tracking:  # the state only; the text is never stored
            with self.db.Session.begin() as s:
                s.add(MoodSignal(user_id=user_id, timestamp=as_utc(timestamp), source="text",
                                 state=result["state"], confidence=result["confidence"],
                                 distress=result["distress"]))
            result["stored"] = True
        return result

    def delete_mood_data(self, user_id: str) -> dict:
        with self.db.Session.begin() as s:
            n_checkins = s.execute(delete(MoodCheckin).where(MoodCheckin.user_id == user_id)).rowcount
            n_signals = s.execute(delete(MoodSignal).where(MoodSignal.user_id == user_id)).rowcount
            n_coach = s.execute(delete(CoachLog).where(CoachLog.user_id == user_id)).rowcount
            row = s.get(UserSettings, user_id)
            if row is not None:
                row.mood_tracking = False
                row.updated_at = utcnow()
        return {"checkins_deleted": n_checkins, "signals_deleted": n_signals, "coach_log_deleted": n_coach,
                "mood_tracking": False}

    # ----- readings -------------------------------------------------------------------------------
    def _latest(self, model, user_id: str, at: datetime):
        with self.db.Session() as s:
            return s.execute(select(model).where(model.user_id == user_id, model.timestamp <= at)
                             .order_by(model.timestamp.desc(), model.id.desc()).limit(1)).scalar_one_or_none()

    def mood(self, user_id: str, at: datetime | None = None, events: pd.DataFrame | None = None) -> dict:
        at = as_utc(at)
        settings = self.settings(user_id)
        if not settings.mood_tracking:
            return {"tracking": False, "reading": None, "behaviour": None}
        checkin = self._latest(MoodCheckin, user_id, at)
        signal = self._latest(MoodSignal, user_id, at)
        events = self.study.user_events(user_id, at) if events is None else events
        behaviour = read_behaviour(events, at, settings.timezone)
        reading = fuse(
            at,
            checkin=None if checkin is None else {"timestamp": checkin.timestamp, "energy": checkin.energy,
                                                  "stress": checkin.stress},
            text=None if signal is None else {"timestamp": signal.timestamp, "state": signal.state,
                                              "confidence": signal.confidence},
            behaviour=behaviour)
        return {"tracking": True, "reading": reading.to_dict(),
                "behaviour": {"state": behaviour.state, "reasons": behaviour.reasons,
                              "signals": {k: (None if pd.isna(v) else v) for k, v in behaviour.signals.items()}}}

    def progress(self, user_id: str, at: datetime | None = None, events: pd.DataFrame | None = None,
                 mastery_now: pd.DataFrame | None = None) -> dict:
        at = as_utc(at)
        events = self.study.user_events(user_id, at) if events is None else events

        def mastery_fn(ev: pd.DataFrame) -> pd.DataFrame:
            if mastery_now is not None and len(ev) == len(events):
                return mastery_now  # already computed for all answers up to `at`
            return self.study.mastery_from_events(ev, user_id)

        return weekly_progress(events, pd.Timestamp(at), mastery_fn, self.settings(user_id).timezone)

    def coach(self, user_id: str, at: datetime | None = None, days_until_exam: float | None = None,
              exam_weights: dict[str, float] | None = None, message: str | None = None,
              checkin: tuple[int, int] | None = None) -> dict:
        """Everything the coach needs, computed once from one read of the user's answers.
        checkin = (energy, stress) from the "How's your brain today?" tap: stored like POST /checkin when
        mood tracking is on; otherwise used for this one suggestion and not stored (opt-in rule)."""
        at = as_utc(at)
        settings = self.settings(user_id)
        stored = False
        if checkin is not None and settings.mood_tracking:
            self.add_checkin(user_id, checkin[0], checkin[1], at)
            stored = True
        analysis = self.analyze_message(user_id, message, at) if message else None
        events = self.study.user_events(user_id, at)
        mood = self.mood(user_id, at, events)
        state = mood["reading"]["state"] if mood["tracking"] else "okay"
        if checkin is not None and not mood["tracking"]:
            state = checkin_state(*checkin)
        if days_until_exam is None and settings.exam_date is not None:
            local_today = pd.Timestamp(at).tz_convert(settings.timezone).date()
            days = float((settings.exam_date - local_today).days)
            days_until_exam = days if days >= 0 else None  # a past exam is no exam (the nudges agree)
        recall = self.study.recall_table(user_id, at, events=events)
        mastery = self.study.mastery_from_events(events, user_id)
        progress = self.progress(user_id, at, events, mastery_now=mastery)
        recall_now = dict(zip(recall.index, recall["p_recall"], strict=True)) if len(recall) else {}
        mastery_now = dict(zip(mastery["concept_id"], mastery["mastery"], strict=True)) if len(mastery) else {}
        weak = weak_spots(mastery_now, exam_weights, recall_now, top_k=10) if exam_weights else pd.DataFrame()
        x = CoachInput(
            mood=state,
            distress=bool(analysis and analysis["distress"]),
            trend=progress["trend"]["label"],
            days_until_exam=days_until_exam,
            local_hour=pd.Timestamp(at).tz_convert(settings.timezone).hour,
            reviews=[{"concept_id": c, "p_recall_now": float(p)} for c, p in recall_now.items()],
            weak_spots=weak[["concept_id", "score"]].to_dict("records") if len(weak) else [],
            mastery=[{"concept_id": c, "mastery": float(m)} for c, m in mastery_now.items()],
        )
        rec = recommend(x).to_dict()
        if rec["kind"] == "support":
            rec["support"] = analysis["support"]
        n_fading = sum(r["p_recall_now"] < 0.9 for r in x.reviews)
        context = {"mood": state if mood["tracking"] else None, "days_until_exam": days_until_exam,
                   "trend": x.trend, "fading_concepts": n_fading, "local_hour": x.local_hour}
        # a one-off check-in of a user who did not opt in shaped this suggestion: don't keep a trace of it
        rec = self.apply_policy(user_id, at, rec, context, log=mood["tracking"] or checkin is None)
        return {"recommendation": rec,
                "inputs": {"mood": state, "mood_tracking": mood["tracking"], "checkin_stored": stored, "trend": x.trend,
                           "days_until_exam": days_until_exam, "local_hour": x.local_hour,
                           "fading_concepts": n_fading, "progress_headline": progress["headline"]}}

    def apply_policy(self, user_id: str, at: datetime, rec: dict, context: dict, log: bool = True) -> dict:
        """Phase 4c: keep the rule's study method or swap it (exploration / the learned policy), and log the
        suggestion with its propensity. The same situation within 2 hours gets the same suggestion (no new
        draw and no new row), so reloading the Today screen doesn't reshuffle the plan or flood the log."""
        rec = {**rec, "policy": "rules", "rule_method": rec.get("method"), "log_id": None}
        if rec["kind"] != "study" or rec["rule"] not in STUDY_RULES or rec.get("method") is None or not log:
            return rec
        with self.db.Session() as s:
            last = s.execute(select(CoachLog).where(CoachLog.user_id == user_id, CoachLog.timestamp <= at,
                                                    CoachLog.timestamp > at - SESSION_WINDOW)
                             .order_by(CoachLog.timestamp.desc(), CoachLog.id.desc()).limit(1)).scalar_one_or_none()
        if (last is not None and last.rule == rec["rule"] and last.rule_method == rec["method"]
                and np.array_equal(context_vector(last.context), context_vector(context))):
            decision, log_id = Decision(last.method, last.propensity, last.policy, None), last.id
        else:
            decision = self.policy.decide(rec["rule"], rec["method"], context, seed=(user_id, at.isoformat()))
            row = CoachLog(user_id=user_id, timestamp=at, rule=rec["rule"], rule_method=rec["method"],
                           method=decision.method, propensity=decision.propensity, policy=decision.policy,
                           context=context)
            with self.db.Session.begin() as s:
                s.add(row)
            log_id = row.id
        rec = switch_method(rec, decision.method, decision.policy)
        return {**rec, "policy": decision.policy, "log_id": log_id}
