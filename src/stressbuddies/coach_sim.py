"""SIMULATED students for the bandit coach (Phase 4c dry run). These are not real students.

Whether a study method "works" for a tired / stressed / motivated student is exactly what nobody knows yet:
it is what the beta's logs are for. To test the bandit pipeline before the beta, this module invents students
whose answer to that question is KNOWN, then checks whether the pipeline finds it and how much data it needs.

Each evening a student opens the app with probability 0.8. Their situation (the context) is drawn:
mood (stressed more often before an exam), days to the next exam (exams on days 10 and 20 of each 21-day
block), progress trend, topics fading, the hour. Only students who opted in to mood tracking (60%) show
their mood to the coach; the others look "okay" to the rules and have no mood in the log, like in the app.

The coach (the real `stressbuddies.coach.recommend`) picks a method; with probability epsilon it is replaced
by a random one (`bandit.explore`), and the suggestion is logged with its propensity, like in the API. Then:
  * the student starts a session within 2 hours with P = sigmoid(start logit), and
  * the session goes well (accuracy above their usual) with P = sigmoid(good logit).
Both logits depend on the TRUE mood, the context and the method (TRUTHS below) plus each student's own taste
for each method (sd 0.4). Answers are written to an answer log, and the reward is computed from that log by
the same `rewards_from_logs` the real beta will use.

Two made-up truths:
  * "differs": mostly what the rules assume, but motivated students do best with mock exams (the rules say
    Pomodoros) and frustrated students with quick flashcards (the rules say worked examples). The best
    possible policy is better than the rules, so a working pipeline should eventually find that.
  * "rules": whatever the rules pick is best (+0.6), the rest is equal. A learned policy cannot beat the
    rules here, so the serving gate must say no (a false-alarm check).

Common random numbers: the contexts and each suggestion's random draws come from their own streams, so two
policies run on the same seed meet the same situations and the same luck; only their choices differ. That
makes "true value of policy A minus policy B" precise with a few thousand simulated suggestions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stressbuddies.bandit import ARMS, explore
from stressbuddies.coach import CoachInput, recommend

MOOD_P = {"motivated": 0.2, "okay": 0.35, "tired": 0.2, "stressed": 0.15, "frustrated": 0.1}
MOOD_P_EXAM = {"motivated": 0.15, "okay": 0.2, "tired": 0.2, "stressed": 0.35, "frustrated": 0.1}
HOURS = np.array([19, 20, 21, 22, 23, 0, 1])
HOUR_P = np.array([0.15, 0.2, 0.2, 0.2, 0.13, 0.08, 0.04])

# start-logit effect of each method, by TRUE mood ("differs" truth)
MOOD_EFFECT = {
    "motivated": {"pomodoro": 0.2, "mock_exam": 0.8, "flashcards": 0.0, "worked_examples": 0.1, "feynman": 0.3},
    "okay": {"pomodoro": 0.4, "flashcards": 0.3, "mock_exam": -0.1, "worked_examples": 0.1, "feynman": -0.2},
    "tired": {"flashcards": 0.5, "pomodoro": -0.4, "mock_exam": -0.9, "worked_examples": -0.3, "feynman": -0.6},
    "stressed": {"pomodoro": 0.4, "flashcards": 0.3, "mock_exam": -0.3, "worked_examples": 0.0, "feynman": -0.4},
    "frustrated": {"worked_examples": 0.2, "flashcards": 0.8, "pomodoro": 0.0, "mock_exam": -0.6, "feynman": -0.3},
}
TRUTHS = ("differs", "rules")


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class CoachSimConfig:
    n_students: int = 15
    days: int = 21
    seed: int = 0
    start: str = "2026-12-07"  # a Monday
    tz: str = "Asia/Taipei"
    open_prob: float = 0.8
    opt_in: float = 0.6  # share of students who turned mood tracking on
    epsilon: float = 0.2
    truth: str = "differs"
    taste_sd: float = 0.4


def exam_days(day: int) -> int:
    """Days until the next exam: exams on days 10 and 20 of every 21-day block."""
    d = day % 21
    return 10 - d if d <= 10 else 20 - d


def draw_context(rng: np.random.Generator, day: int) -> dict:
    days = exam_days(day)
    probs = MOOD_P_EXAM if days <= 3 else MOOD_P
    mood = rng.choice(list(probs), p=list(probs.values()))
    return {"true_mood": str(mood), "days_until_exam": float(days),
            "trend": str(rng.choice(["improving", "steady", "plateau", "declining"], p=[0.35, 0.45, 0.12, 0.08])),
            "fading_concepts": int(rng.poisson(2 + day % 21 / 5)), "local_hour": int(rng.choice(HOURS, p=HOUR_P))}


def rule_pick(ctx: dict) -> tuple[int, str | None]:
    """What the real coach suggests for what it can see (mood = 'okay' when it isn't shared)."""
    x = CoachInput(mood=ctx["mood"] or "okay", trend=ctx["trend"], days_until_exam=ctx["days_until_exam"],
                   local_hour=ctx["local_hour"],
                   reviews=[{"concept_id": f"c{i}", "p_recall_now": 0.5} for i in range(ctx["fading_concepts"])],
                   mastery=[{"concept_id": "c0", "mastery": 0.4}])
    rec = recommend(x)
    return rec.rule, rec.method


def true_logits(ctx: dict, method: str, truth: str, rule_method: str | None) -> tuple[float, float]:
    """(start logit, good-session logit) for this TRUE situation and method, before the student's taste."""
    days = ctx["days_until_exam"]
    exam3, exam7 = days is not None and days <= 3, days is not None and days <= 7
    late = ctx["local_hour"] >= 22 or ctx["local_hour"] < 5
    stuck = ctx["trend"] in ("plateau", "declining")
    start = 0.3 - 0.8 * late + 0.4 * exam3
    if truth == "rules":
        return start + 0.6 * (method == rule_method), 0.0
    mood = ctx["true_mood"]
    start += MOOD_EFFECT[mood][method]
    start += 0.6 * (exam3 and method == "mock_exam") + 0.6 * (stuck and method == "feynman") \
        + 0.4 * (late and method == "flashcards")
    good = (0.4 * (mood == "frustrated" and method == "worked_examples") + 0.4 * (exam7 and method == "mock_exam")
            + 0.4 * (stuck and method == "feynman") - 0.2 * (method == "flashcards"))
    return start, good


Policy = Callable[[dict, str | None], str]  # (visible context, rule's method) -> method


def simulate_coach(cfg: CoachSimConfig, policy: Policy | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(coach log, answer log) in the app's formats. policy = what to suggest before exploration
    (default: the rules); cfg.epsilon of the time a random method instead."""
    root = np.random.SeedSequence([cfg.seed, 7])
    s_students, s_ctx, s_draws, s_explore = (np.random.default_rng(s) for s in root.spawn(4))
    start_day = pd.Timestamp(cfg.start, tz=cfg.tz)
    logs, events = [], []
    for s in range(cfg.n_students):
        uid = f"sim{cfg.seed}-{s:03d}"
        opted_in = s_students.random() < cfg.opt_in
        taste = dict(zip(ARMS, s_students.normal(0, cfg.taste_sd, len(ARMS)), strict=True))
        base_acc = float(s_students.uniform(0.45, 0.8))
        for day in range(cfg.days):
            ctx = draw_context(s_ctx, day)
            u_open, u_minute, u_start, u_good, u_gap, u_n = s_draws.random(6)
            acc_draws = s_draws.random(16)
            if u_open >= cfg.open_prob:
                continue
            ctx["mood"] = ctx["true_mood"] if opted_in else None
            rule, rule_method = rule_pick(ctx)
            if rule_method is None:  # sleep / support: not a study suggestion, not logged
                continue
            base = rule_method if policy is None else policy(ctx, rule_method)
            method, prop, _ = explore(base, cfg.epsilon, s_explore)
            hour = ctx["local_hour"]
            t = start_day + pd.Timedelta(days=day + (hour < 5), hours=hour, minutes=int(u_minute * 50))
            logs.append({"user_id": uid, "timestamp": t.tz_convert("UTC"), "rule": rule, "rule_method": rule_method,
                         "method": method, "propensity": prop,
                         "policy": "rules" if method == rule_method else ("explore" if method != base else "bandit"),
                         **{k: ctx[k] for k in ("mood", "days_until_exam", "trend", "fading_concepts", "local_hour")},
                         "true_mood": ctx["true_mood"]})
            z_start, z_good = true_logits(ctx, method, cfg.truth, rule_method)
            if u_start >= sigmoid(z_start + taste[method]):
                continue
            good = u_good < sigmoid(z_good)
            acc = float(np.clip(base_acc + (0.15 if good else -0.15), 0.05, 0.95))
            n = 5 + int(u_n * 11)
            t0 = t + pd.Timedelta(minutes=5 + int(u_gap * 55))
            for k in range(n):
                events.append({"user_id": uid, "concept_id": f"sim:c{k % 7}",
                               "timestamp": (t0 + pd.Timedelta(seconds=40 * k)).tz_convert("UTC"),
                               "correct": int(acc_draws[k] < acc)})
    log_cols = ["user_id", "timestamp", "rule", "rule_method", "method", "propensity", "policy", "mood",
                "days_until_exam", "trend", "fading_concepts", "local_hour", "true_mood"]
    return (pd.DataFrame(logs, columns=log_cols),
            pd.DataFrame(events, columns=["user_id", "concept_id", "timestamp", "correct"]))


def oracle_policy(truth: str) -> Policy:
    """Knows the true mood and the truth table (not each student's taste): an upper bound."""
    def pick(ctx: dict, rule_method: str | None) -> str:
        def value(m):
            zs, zg = true_logits(ctx, m, truth, rule_method)
            return sigmoid(zs) * (0.5 + 0.5 * sigmoid(zg))
        return max(ARMS, key=value)
    return pick
