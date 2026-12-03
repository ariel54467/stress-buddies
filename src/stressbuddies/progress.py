"""Progress tracking (Phase 1b, M5c): a weekly progress score + a trend test that spots "stuck" early.

    mastery gain   how much BKT P(know) rose this week, summed over concepts (study brain)
    streak         consecutive days with at least one answer
    accuracy trend this week vs last week, and a Mann-Kendall test on daily accuracy (last 14 days)

Trend labels: improving / declining (significant trend, p < 0.10), plateau (still studying, but no
trend, no accuracy change and almost no mastery gain = stuck), steady, or "not enough data".
Weekly score (0-100), deliberately simple so the UI can explain it:
    50 x min(mastery gain / 2, 1)  +  25 x min(study days / 5, 1)  +  25 x accuracy change on a +-10 pp scale
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from stressbuddies.mood.behaviour import DEFAULT_TZ

TREND_DAYS = 14
MIN_DAILY_ANSWERS = 5  # a day counts for the trend test only with this many answers
MIN_TREND_DAYS = 5
P_VALUE = 0.10
FULL_MASTERY_GAIN = 2.0  # "two concepts' worth" of P(know) gained in a week = full marks


def daily_activity(events: pd.DataFrame, now, tz: str = DEFAULT_TZ, days: int = 28) -> pd.DataFrame:
    """One row per local calendar day (oldest first): answers, correct, accuracy (NaN if none)."""
    today = pd.Timestamp(now).tz_convert(tz).normalize().tz_localize(None)
    index = pd.date_range(today - pd.Timedelta(days=days - 1), today, freq="D")
    if events.empty:
        return pd.DataFrame({"answers": 0, "correct": 0, "accuracy": np.nan}, index=index)
    day = pd.to_datetime(events["timestamp"], utc=True).dt.tz_convert(tz).dt.normalize().dt.tz_localize(None)
    g = events.assign(day=day.to_numpy()).groupby("day")["correct"].agg(answers="size", correct="sum")
    out = g.reindex(index, fill_value=0)
    out["accuracy"] = np.where(out["answers"] > 0, out["correct"] / out["answers"].clip(lower=1), np.nan)
    return out


def study_streak(daily: pd.DataFrame) -> int:
    """Consecutive days with answers, ending today (or yesterday, if today has none yet)."""
    studied = (daily["answers"] > 0).to_numpy()[::-1]
    if len(studied) and not studied[0]:
        studied = studied[1:]
    streak = 0
    for s in studied:
        if not s:
            break
        streak += 1
    return streak


def trend_test(daily: pd.DataFrame) -> dict:
    recent = daily.tail(TREND_DAYS)
    used = recent[recent["answers"] >= MIN_DAILY_ANSWERS]
    if len(used) < MIN_TREND_DAYS:
        return {"label": "not enough data", "tau": None, "p_value": None, "days_used": len(used)}
    x = (used.index - used.index[0]).days.to_numpy()
    tau, p = kendalltau(x, used["accuracy"].to_numpy())
    tau, p = float(np.nan_to_num(tau)), float(1.0 if np.isnan(p) else p)
    label = ("improving" if tau > 0 else "declining") if p < P_VALUE else "no clear trend"
    return {"label": label, "tau": round(tau, 3), "p_value": round(p, 4), "days_used": len(used)}


def _week(events: pd.DataFrame, start, end) -> pd.DataFrame:
    t = pd.to_datetime(events["timestamp"], utc=True)
    return events[(t > start) & (t <= end)]


def weekly_progress(events: pd.DataFrame, now, mastery_fn: Callable[[pd.DataFrame], pd.DataFrame],
                    tz: str = DEFAULT_TZ) -> dict:
    """events: one user's answers (timestamp, concept_id, correct) up to `now`.
    mastery_fn(events) -> DataFrame(concept_id, mastery, start): BKT state after those events."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    week_start, prev_start = now - pd.Timedelta(days=7), now - pd.Timedelta(days=14)
    this, last = _week(events, week_start, now), _week(events, prev_start, week_start)
    daily = daily_activity(events, now, tz)

    # mastery gained this week: now vs. a week ago (concepts started this week: vs. their start value)
    t = pd.to_datetime(events["timestamp"], utc=True)
    after = mastery_fn(events).set_index("concept_id") if len(events) else pd.DataFrame()
    before = mastery_fn(events[t <= week_start]).set_index("concept_id") if (t <= week_start).any() else pd.DataFrame()
    gains = {}
    for c in this["concept_id"].unique():
        base = before.loc[c, "mastery"] if c in before.index else after.loc[c, "start"]
        gains[c] = float(after.loc[c, "mastery"] - base)
    gain = float(sum(gains.values()))

    def acc(df):
        return float(df["correct"].mean()) if len(df) >= 10 else None

    acc_this, acc_last = acc(this), acc(last)
    change_pp = None if acc_this is None or acc_last is None else 100 * (acc_this - acc_last)
    change_rel = None if change_pp is None or not acc_last else 100 * (acc_this - acc_last) / acc_last
    study_days = int((daily.tail(7)["answers"] > 0).sum())
    trend = trend_test(daily)
    if (trend["label"] == "no clear trend" and study_days >= 3 and gain < 0.1
            and (change_pp is None or abs(change_pp) < 5)):
        trend["label"] = "plateau"
    elif trend["label"] == "no clear trend":
        trend["label"] = "steady"

    score = (50 * min(max(gain, 0.0) / FULL_MASTERY_GAIN, 1.0) + 25 * min(study_days / 5, 1.0)
             + 12.5 + 12.5 * (0.0 if change_pp is None else float(np.clip(change_pp / 10, -1, 1))))
    streak = study_streak(daily)
    return {
        "week": {"answers": len(this), "accuracy": acc_this, "study_days": study_days,
                 "mastery_gain": round(gain, 3), "concepts_improved": int(sum(g > 0.05 for g in gains.values()))},
        "last_week": {"answers": len(last), "accuracy": acc_last,
                      "study_days": int((daily.iloc[-14:-7]["answers"] > 0).sum())},
        "accuracy_change_pp": None if change_pp is None else round(change_pp, 1),
        "accuracy_change_pct": None if change_rel is None else round(change_rel, 1),
        "streak_days": streak,
        "trend": trend,
        "score": round(score),
        "headline": _headline(acc_this, acc_last, change_rel, streak, trend["label"], len(this)),
    }


def _headline(acc_this, acc_last, change_rel, streak, trend, answers) -> str:
    if answers == 0:
        return "No answers this week yet."
    parts = []
    if change_rel is not None and abs(change_rel) >= 5:
        parts.append(f"scores {'up' if change_rel > 0 else 'down'} {abs(change_rel):.0f}% this week "
                     f"({acc_last:.0%} -> {acc_this:.0%})")
    elif acc_this is not None:
        parts.append(f"{acc_this:.0%} right this week")
    if trend == "plateau":
        parts.append("looks like a plateau: time to switch methods")
    elif trend == "declining":
        parts.append("accuracy trending down")
    if streak >= 3:
        parts.append(f"{streak}-day streak")
    text = ", ".join(parts) or f"{answers} answers this week"
    return text[0].upper() + text[1:]
