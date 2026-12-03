"""Phase 1b: the coach (M5d) and progress tracking (M5c)."""

import numpy as np
import pandas as pd
import pytest

from stressbuddies.coach import BREAKS, DAILY_REVIEW_CAP, METHODS, CoachInput, recommend
from stressbuddies.mood.states import STATES
from stressbuddies.progress import daily_activity, study_streak, trend_test, weekly_progress

REVIEWS = [{"concept_id": f"c{i}", "p_recall_now": p} for i, p in enumerate([0.5, 0.7, 0.95, 0.6, 0.97])]
MASTERY = [{"concept_id": "laplace", "mastery": 0.3}, {"concept_id": "kcl", "mastery": 0.98}]


# ----------------------------------------------------------------------------- coach
def test_the_plans_two_example_rules():
    r = recommend(CoachInput(mood="stressed", days_until_exam=2, mastery=MASTERY))
    assert (r.method, r.minutes, r.break_type) == ("mock_exam", 15, "walk") and r.focus[0] == "laplace"
    r = recommend(CoachInput(mood="tired", days_until_exam=None, reviews=REVIEWS))
    assert (r.method, r.minutes) == ("flashcards", 10) and "rest" in r.then
    assert r.focus == ["c0", "c3", "c1"]  # fading only (below 90%), weakest first


def test_distress_means_support_and_no_study_tips():
    r = recommend(CoachInput(mood="motivated", distress=True, days_until_exam=1, reviews=REVIEWS))
    assert r.kind == "support" and r.method is None and r.minutes is None


@pytest.mark.parametrize(("x", "rule", "method"), [
    (CoachInput(mood="tired", local_hour=1), 1, None),
    (CoachInput(mood="stressed", days_until_exam=10, mastery=MASTERY), 3, "pomodoro"),
    (CoachInput(mood="tired", days_until_exam=5, reviews=REVIEWS), 5, "flashcards"),
    (CoachInput(mood="frustrated", mastery=MASTERY), 6, "worked_examples"),
    (CoachInput(mood="okay", trend="plateau", mastery=MASTERY), 7, "feynman"),
    (CoachInput(mood="okay", days_until_exam=3, mastery=MASTERY), 8, "mock_exam"),
    (CoachInput(mood="motivated", mastery=MASTERY), 10, "pomodoro"),
    (CoachInput(mood="okay", reviews=REVIEWS), 11, "pomodoro"),
])
def test_each_rule(x, rule, method):
    r = recommend(x)
    assert (r.rule, r.method) == (rule, method)
    if rule == 1:
        assert r.kind == "break" and r.break_type == "sleep"


def test_review_queue_is_weakest_first_and_capped():
    reviews = [{"concept_id": f"c{i}", "p_recall_now": 0.3 + 0.02 * i} for i in range(15)]
    r = recommend(CoachInput(mood="okay", reviews=reviews))
    assert r.rule == 9 and r.method == "flashcards"
    assert len(r.focus) == DAILY_REVIEW_CAP and r.focus == [f"c{i}" for i in range(DAILY_REVIEW_CAP)]


def test_done_when_any_mood_and_progress_state_gets_a_method_length_or_break():
    """Phase 1b "done when": given a mood and progress state, the coach returns a method, session length or break."""
    for mood in STATES:
        for exam in (None, 0, 1, 2, 3, 6, 14, 60):
            for trend in ("improving", "steady", "plateau", "declining", "not enough data"):
                for hour in (1, 15):
                    r = recommend(CoachInput(mood=mood, trend=trend, days_until_exam=exam, local_hour=hour,
                                             reviews=REVIEWS, mastery=MASTERY))
                    ok_study = r.kind == "study" and r.method in METHODS and r.minutes and r.minutes > 0
                    ok_break = r.kind == "break" and r.break_type in BREAKS
                    assert ok_study or ok_break, (mood, exam, trend, hour, r)
                    assert r.message and r.reasons


# ----------------------------------------------------------------------------- progress
TPE = "Asia/Taipei"
NOW = pd.Timestamp("2026-12-01 20:00", tz=TPE).tz_convert("UTC")


def _answers(acc_by_day: dict[int, float], per_day: int = 20, seed: int = 0) -> pd.DataFrame:
    """acc_by_day: {days ago: accuracy}. Answers at 15:00 local, exactly round(acc * n) right."""
    rows = []
    for d, acc in acc_by_day.items():
        start = (NOW.tz_convert(TPE).normalize() - pd.Timedelta(days=d) + pd.Timedelta(hours=15)).tz_convert("UTC")
        k = round(per_day * acc)
        right = np.random.default_rng(seed + d).permutation([1] * k + [0] * (per_day - k))
        for j in range(per_day):
            rows.append({"timestamp": start + pd.Timedelta(minutes=j), "concept_id": f"c{j % 3}",
                         "correct": int(right[j])})
    return pd.DataFrame(rows).sort_values("timestamp", ignore_index=True)


def _mastery_from_accuracy(ev: pd.DataFrame) -> pd.DataFrame:
    """Stand-in for BKT: mastery = accuracy so far on the concept, start = 0.5."""
    g = ev.groupby("concept_id")["correct"].mean()
    return pd.DataFrame({"concept_id": g.index, "mastery": g.to_numpy(), "start": 0.5})


def test_streak_and_daily_table():
    daily = daily_activity(_answers({0: 0.8, 1: 0.8, 2: 0.8, 4: 0.8}), NOW, TPE)
    assert daily["answers"].iloc[-1] == 20 and study_streak(daily) == 3
    daily = daily_activity(_answers({1: 0.8, 2: 0.8}), NOW, TPE)
    assert study_streak(daily) == 2  # nothing yet today: the streak ending yesterday still counts


def test_trend_test_spots_improvement_decline_and_noise():
    up = daily_activity(_answers({d: 0.4 + 0.04 * (13 - d) for d in range(14)}), NOW, TPE)
    down = daily_activity(_answers({d: 0.9 - 0.04 * (13 - d) for d in range(14)}), NOW, TPE)
    flat = daily_activity(_answers({d: [0.7, 0.75, 0.65][d % 3] for d in range(14)}), NOW, TPE)
    assert trend_test(up)["label"] == "improving" and trend_test(down)["label"] == "declining"
    assert trend_test(flat)["label"] == "no clear trend"
    assert trend_test(daily_activity(_answers({0: 0.8, 1: 0.8}), NOW, TPE))["label"] == "not enough data"


def test_weekly_progress_reports_score_changes_like_the_plan():
    ev = _answers({**{d: 0.60 for d in range(7, 14)}, **{d: 0.70 for d in range(0, 7)}})
    p = weekly_progress(ev, NOW, _mastery_from_accuracy, TPE)
    assert p["accuracy_change_pct"] == pytest.approx(16.7, abs=0.1)
    assert p["headline"].startswith("Scores up 17% this week (60% -> 70%)")
    assert p["streak_days"] == 14 and 0 <= p["score"] <= 100


def test_studying_without_progress_is_a_plateau():
    ev = _answers({d: [0.7, 0.75, 0.65][d % 3] for d in range(14)})
    frozen = lambda e: pd.DataFrame({"concept_id": ["c0", "c1", "c2"], "mastery": 0.6, "start": 0.6})  # noqa: E731
    p = weekly_progress(ev, NOW, frozen, TPE)
    assert p["trend"]["label"] == "plateau" and "plateau" in p["headline"]
