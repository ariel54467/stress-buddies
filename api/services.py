"""The study brain behind the endpoints: reads answer events, asks the two models, builds answers.

Forgetting model -> P(recall) now and the next review time (stressbuddies.forgetting)
Knowledge tracing -> BKT mastery per concept (stressbuddies.tracing.bkt)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import case, func, select

from api.db import AnswerEvent, Database
from stressbuddies.events import concept_state
from stressbuddies.forgetting.predictor import load_recall_model
from stressbuddies.forgetting.scheduler import days_until_threshold
from stressbuddies.tracing.bkt import BKT, MASTERY_THRESHOLD
from stressbuddies.tracing.weak_spots import weak_spots


def utcnow() -> datetime:
    return datetime.now(UTC)


def as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return utcnow()
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


MIN_POPULATION_ANSWERS = 200  # below this, use the population accuracy stored with the BKT model


def load_bkt(models_dir: Path) -> BKT:
    path = Path(models_dir) / "bkt_params.json"
    return BKT.load(path) if path.exists() else BKT()


class StudyBrain:
    def __init__(self, db: Database, models_dir: Path, threshold: float = 0.9):
        self.db = db
        self.recall_model = load_recall_model(models_dir)
        self.bkt = load_bkt(models_dir)
        self.threshold = threshold

    # ----- writes ---------------------------------------------------------------------------
    def log_answer(self, user_id: str, concept_id: str, correct: bool, response_time: float | None,
                   timestamp: datetime | None, source: str) -> AnswerEvent:
        ev = AnswerEvent(user_id=user_id, concept_id=concept_id, correct=correct,
                         response_time=response_time, timestamp=as_utc(timestamp), source=source)
        with self.db.Session.begin() as s:
            s.add(ev)
        return ev

    # ----- reads ----------------------------------------------------------------------------
    def user_events(self, user_id: str, at: datetime | None = None) -> pd.DataFrame:
        q = select(AnswerEvent.concept_id, AnswerEvent.timestamp, AnswerEvent.correct,
                   AnswerEvent.response_time).where(AnswerEvent.user_id == user_id)
        if at is not None:
            q = q.where(AnswerEvent.timestamp <= at)
        with self.db.Session() as s:
            rows = s.execute(q.order_by(AnswerEvent.timestamp, AnswerEvent.id)).all()
        df = pd.DataFrame(rows, columns=["concept_id", "timestamp", "correct", "response_time"])
        df["correct"] = df["correct"].astype(int)
        df["response_time"] = df["response_time"].astype(float)
        return df

    def item_stats(self, concepts: list[str], at: datetime | None = None,
                   exclude_user: str | None = None) -> pd.DataFrame:
        """Answers on these concepts up to `at` by ALL users (how hard the concept is), or by everyone
        except `exclude_user` (how classmates did)."""
        if not concepts:
            return pd.DataFrame(columns=["concept_id", "n", "c"])
        q = (select(AnswerEvent.concept_id, func.count().label("n"),
                    func.sum(case((AnswerEvent.correct, 1), else_=0)).label("c"))
             .where(AnswerEvent.concept_id.in_(concepts)))
        if at is not None:
            q = q.where(AnswerEvent.timestamp <= at)
        if exclude_user is not None:
            q = q.where(AnswerEvent.user_id != exclude_user)
        with self.db.Session() as s:
            return pd.DataFrame(s.execute(q.group_by(AnswerEvent.concept_id)).all(), columns=["concept_id", "n", "c"])

    def population_accuracy(self) -> float | None:
        """Share of right answers over all users, once there is enough data to trust it."""
        with self.db.Session() as s:
            n, c = s.execute(select(func.count(), func.sum(case((AnswerEvent.correct, 1), else_=0)))).one()
        return float(c) / n if n and n >= MIN_POPULATION_ANSWERS else None

    # ----- forgetting model -----------------------------------------------------------------
    def recall_table(self, user_id: str, at: datetime | None = None, relative: bool = False,
                     events: pd.DataFrame | None = None) -> pd.DataFrame:
        """One row per concept the user has answered: P(recall) at `at` + next review time.
        `events` = this user's answers up to `at`, if the caller already loaded them."""
        at = as_utc(at)
        ev = self.user_events(user_id, at) if events is None else events
        if ev.empty:
            return pd.DataFrame()
        state = concept_state(ev.drop(columns="response_time"), self.item_stats(sorted(ev["concept_id"].unique()), at),
                              pd.Timestamp(at))
        state["p_recall"] = self.recall_model.predict(state)
        interval = days_until_threshold(self.recall_model.predict, state.drop(columns="last_review"),
                                        threshold=self.threshold, relative=relative)
        state["next_review_at"] = state["last_review"] + pd.to_timedelta(
            pd.Series(interval, index=state.index), unit="D")
        state["due"] = state["next_review_at"] <= pd.Timestamp(at)
        return state.sort_values("next_review_at")

    # ----- knowledge tracing ----------------------------------------------------------------
    def mastery_table(self, user_id: str, concept_id: str | None = None) -> pd.DataFrame:
        ev = self.user_events(user_id)
        return self.mastery_from_events(ev, user_id, None if concept_id is None else [concept_id])

    def mastery_from_events(self, ev: pd.DataFrame, user_id: str, wanted: list[str] | None = None) -> pd.DataFrame:
        """BKT P(knows it) per concept after the answers in `ev` (one user, time order).

        Concepts without fitted parameters (all EECS concepts) start from the personal prior: the
        user's accuracy BEFORE their first answer on the concept (so on other concepts) and other
        users' accuracy on it. `start` = P(know) before the first answer, `prev_mastery` = before the latest."""
        cols = ["concept_id", "mastery", "mastered", "n_answers", "accuracy", "params", "start", "prev_mastery"]
        if ev.empty:
            return pd.DataFrame(columns=cols)
        wanted = set(ev["concept_id"].unique() if wanted is None else wanted)
        personal = self.bkt.personal
        if personal is not None:
            others = self.item_stats(sorted(wanted), exclude_user=user_id).set_index("concept_id")
            m_pop = self.population_accuracy()
        # answers BEFORE each concept's first answer, from cumulative counts (ev is in time order)
        secs = (pd.to_datetime(ev["timestamp"], utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
        correct = ev["correct"].to_numpy(np.int64)
        cum_correct = np.r_[0, np.cumsum(correct)]
        concept = ev["concept_id"].to_numpy()
        rows = []
        for c in sorted(wanted):
            idx = np.flatnonzero(concept == c)
            if not len(idx):
                continue
            params, source = self.bkt.params_for(c)
            start = params.prior
            if source == "default" and personal is not None:
                n_before = int(np.searchsorted(secs, secs[idx[0]], side="left"))  # strictly earlier answers
                n_o, c_o = (others.loc[c, "n"], others.loc[c, "c"]) if c in others.index else (0, 0)
                start = personal.start(params.prior, n_before, int(cum_correct[n_before]),
                                       float(n_o), float(c_o), m_pop)
                source = "personal"
            m, traj = self.bkt.mastery(correct[idx], c, start=start)
            rows.append({"concept_id": c, "mastery": m, "mastered": m >= MASTERY_THRESHOLD, "n_answers": len(idx),
                         "accuracy": float(correct[idx].mean()), "params": source, "start": float(start),
                         "prev_mastery": float(traj[-2])})  # before the latest answer (wins: "just mastered")
        return pd.DataFrame(rows, columns=cols)

    def weak_spots(self, user_id: str, exam_weights: dict[str, float], top_k: int) -> pd.DataFrame:
        mastery = self.mastery_table(user_id)
        recall = self.recall_table(user_id)
        return weak_spots(
            dict(zip(mastery["concept_id"], mastery["mastery"], strict=True)),
            exam_weights,
            dict(zip(recall.index, recall["p_recall"], strict=True)) if len(recall) else {},
            top_k=top_k,
        )

    @property
    def model_names(self) -> dict[str, str]:
        rm = self.recall_model
        start = "personal start" if self.bkt.personal is not None else "same start for all"
        return {"forgetting": rm.kind + (f" ({rm.source})" if hasattr(rm, "source") else ""),
                "knowledge_tracing": f"BKT ({len(self.bkt.params)} fitted concepts; new concepts: pooled "
                                     f"defaults + {start})"}


def to_py(x):
    """numpy / pandas scalars -> plain Python for pydantic."""
    if isinstance(x, pd.Timestamp):
        return x.round("us").to_pydatetime()  # Python datetimes stop at microseconds
    if isinstance(x, np.generic):
        return x.item()
    return x
