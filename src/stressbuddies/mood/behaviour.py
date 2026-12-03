"""Behaviour signals from the answer log (M5b, third input): late nights, long gaps, slower answers,
falling accuracy. Rules first, as the plan says; once beta users give check-ins,
train_low_energy_model() learns the same job from data (XGBoost, check-ins as labels).

All times are converted to the user's local time zone (default Asia/Taipei) before "night" or
"day" means anything. A late-night session = answers between 00:00 and 05:00; it is counted for the
evening it started (local time minus 5 h), so studying 23:30-01:30 is ONE late night.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_TZ = "Asia/Taipei"
LATE_START, LATE_END = 0, 5  # local hours [00:00, 05:00)
RECENT_DAYS, BASELINE_DAYS = 3, 14  # "lately" vs "usually"
MIN_ANSWERS = 10  # per period, before comparing accuracy or speed

BEHAVIOUR_FEATURES = ["late_nights_7d", "days_since_last_answer", "study_days_7d", "answers_1d",
                      "avg_daily_answers_14d", "accuracy_recent", "accuracy_before", "accuracy_drop",
                      "rt_ratio", "wrong_streak"]


@dataclass
class BehaviourReading:
    state: str | None  # None = nothing notable
    confidence: float
    reasons: list[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)


def _local(ts, tz: str) -> pd.Series:
    return pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert(tz)


def behaviour_features(events: pd.DataFrame, now, tz: str = DEFAULT_TZ) -> dict:
    """events: one user's answers (timestamp, correct, response_time) up to `now`."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    if events.empty:
        return {f: np.nan for f in BEHAVIOUR_FEATURES} | {"answers_total": 0}
    ev = events.sort_values("timestamp").reset_index(drop=True)
    t = pd.to_datetime(ev["timestamp"], utc=True)
    age_days = ((now - t).dt.total_seconds() / 86400.0).to_numpy()
    local = _local(t, tz)
    correct = ev["correct"].astype(float).to_numpy()
    rt = ev["response_time"].astype(float).to_numpy() if "response_time" in ev else np.full(len(ev), np.nan)

    week = age_days <= 7
    late = week & (local.dt.hour.to_numpy() >= LATE_START) & (local.dt.hour.to_numpy() < LATE_END)
    nights = (local[late] - pd.Timedelta(hours=LATE_END)).dt.date.nunique() if late.any() else 0
    recent = age_days <= RECENT_DAYS
    before = (age_days > RECENT_DAYS) & (age_days <= RECENT_DAYS + BASELINE_DAYS)

    def acc(mask):
        return float(correct[mask].mean()) if mask.sum() >= MIN_ANSWERS else np.nan

    def median_rt(mask):
        vals = rt[mask & np.isfinite(rt)]
        return float(np.median(vals)) if len(vals) >= MIN_ANSWERS else np.nan

    acc_recent, acc_before = acc(recent), acc(before)
    rt_recent, rt_before = median_rt(recent), median_rt(before)
    wrong_streak = 0
    for c in correct[::-1]:
        if c:
            break
        wrong_streak += 1
    return {
        "late_nights_7d": int(nights),
        "days_since_last_answer": float(age_days.min()),
        "study_days_7d": int(local[week].dt.date.nunique()),
        "answers_1d": int((age_days <= 1).sum()),
        "avg_daily_answers_14d": float(((age_days > 1) & (age_days <= 15)).sum() / 14.0),
        "accuracy_recent": acc_recent,
        "accuracy_before": acc_before,
        "accuracy_drop": acc_before - acc_recent,  # NaN unless both periods have enough answers
        "rt_ratio": rt_recent / rt_before if rt_before and np.isfinite(rt_before) else np.nan,
        "wrong_streak": int(wrong_streak),
        "answers_total": len(ev),
    }


def read_behaviour(events: pd.DataFrame, now, tz: str = DEFAULT_TZ) -> BehaviourReading:
    """Rules -> one state (or None) with plain-language reasons."""
    f = behaviour_features(events, now, tz)
    if not f["answers_total"]:
        return BehaviourReading(None, 0.0, ["no answers yet"], f)
    dropping = np.isfinite(f["accuracy_drop"]) and f["accuracy_drop"] >= 0.10
    slower = np.isfinite(f["rt_ratio"]) and f["rt_ratio"] >= 1.3
    reasons = []
    if f["late_nights_7d"] >= 3 and (dropping or slower):
        reasons.append(f"{f['late_nights_7d']} late nights this week")
        reasons.append("accuracy dropping" if dropping else "answering slower than usual")
        return BehaviourReading("tired", 0.7, reasons, f)
    if f["late_nights_7d"] >= 3:
        return BehaviourReading("tired", 0.5, [f"{f['late_nights_7d']} late nights this week"], f)
    if dropping and slower:
        return BehaviourReading("tired", 0.5, ["slower and less accurate than usual"], f)
    if f["wrong_streak"] >= 4:
        return BehaviourReading("frustrated", 0.6, [f"{f['wrong_streak']} wrong answers in a row"], f)
    if f["answers_1d"] >= max(40, 3 * f["avg_daily_answers_14d"]) and f["avg_daily_answers_14d"] > 0:
        return BehaviourReading("stressed", 0.4, [f"{f['answers_1d']} answers today, about "
                                                  f"{f['answers_1d'] / f['avg_daily_answers_14d']:.0f}x usual"], f)
    if (f["study_days_7d"] >= 4 and np.isfinite(f["accuracy_drop"]) and f["accuracy_drop"] <= -0.05):
        return BehaviourReading("motivated", 0.5, [f"studied {f['study_days_7d']} of the last 7 days",
                                                   "accuracy going up"], f)
    if dropping:
        reasons.append("accuracy dropping")
    if f["days_since_last_answer"] >= 5:
        reasons.append(f"{f['days_since_last_answer']:.0f} days since the last session")
    return BehaviourReading(None, 0.0, reasons, f)


def train_low_energy_model(features: pd.DataFrame, low_energy, seed: int = 0):
    """Phase 4: learn 'low energy' (check-in energy <= 2) from behaviour features with XGBoost.
    Ready now, but only meaningful once real beta check-ins exist."""
    from xgboost import XGBClassifier

    model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.9,
                          eval_metric="logloss", random_state=seed)
    model.fit(features[BEHAVIOUR_FEATURES].astype(float), np.asarray(low_energy, int))
    return model
