"""A SIMULATED class beta (Phase 4 dry run). These are not real students.

The real beta needs classmates. To test the Phase 4 retraining pipeline end to end before then, this
generates an answer log in the app's own format (user_id, concept_id, timestamp, correct, response_time)
from students whose memory follows a KNOWN rule, so we can check that retraining finds it.

Ground truth (chosen to look like EECS material, not like Duolingo vocabulary):
  * the concepts are the topics of the three sample lectures (op-amps, Laplace, hashing), unlocked over
    the weeks like a course goes on; each has a difficulty d ~ N(0, 0.8); each student an ability a ~ N(0, 0.6)
  * a concept is learned in its lecture (unlock day, 10:00) with p = sigmoid(learn_bias + a - d), and by
    practising it: each answer to a not-yet-learned topic teaches it with the same p
  * once learned, memory fades with a half-life h (days): P(remember after t days) = 2^(-t/h),
    starting at h0 = 2 * e^(0.5(a - d)) days, so new topics fade within days (Duolingo-style curves
    barely move in a week)
  * right answer: h grows x growth (more if the review came late); wrong answer: h halves (min 0.2 day)
  * P(correct) = recall * (1 - slip) + (1 - recall) * guess, guess = 0.25 (4-option questions)
  * students study on ~70% of days, in the evening, 8-20 questions a session: about half reviews of
    topics they've seen (older ones more likely), half new topics in course order
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stressbuddies.notes.sample_lectures import DECKS
from stressbuddies.notes.text import slug

SKIP_TITLES = ("outline", "summary", "大綱", "recap")


def deck_concepts() -> list[str]:
    """concept ids of the sample lectures, in course order (title / outline / summary slides skipped)."""
    out = []
    for deck in DECKS.values():
        for s in deck["slides"]:
            title = s.get("title", "")
            if s.get("kind") == "title" or not title or any(k in title.lower() for k in SKIP_TITLES):
                continue
            cid = f"{deck['course']}:{slug(title)}"
            if cid not in out:
                out.append(cid)
    return out


@dataclass
class SimConfig:
    n_students: int = 15
    days: int = 21
    seed: int = 0
    start: str = "2026-12-07"  # a Monday
    tz: str = "Asia/Taipei"
    study_prob: float = 0.7
    guess: float = 0.25
    slip: float = 0.08
    h0: float = 2.0  # typical half-life (days) right after learning
    growth: float = 2.5  # half-life x this after a right answer
    learn_bias: float = 1.0  # sigmoid(learn_bias + a - d) = chance one practice teaches the topic
    questions: tuple[int, int] = (8, 20)  # questions per session


def true_recall(h: float, t_days: float) -> float:
    return float(2.0 ** (-max(t_days, 0.0) / h))


def simulate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, dict]:
    """(events, truth). truth has each concept's difficulty and each student's ability, for the report."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    concepts = deck_concepts()
    difficulty = dict(zip(concepts, rng.normal(0.0, 0.8, len(concepts)), strict=True))
    unlock = {c: int(i * cfg.days * 0.6 / len(concepts)) for i, c in enumerate(concepts)}  # course pace
    start = pd.Timestamp(cfg.start, tz=cfg.tz)
    rows = []
    abilities = {}
    for s in range(cfg.n_students):
        user = f"sim-{s:02d}"
        a = float(rng.normal(0.0, 0.6))
        abilities[user] = a
        p_study = float(np.clip(rng.normal(cfg.study_prob, 0.15), 0.3, 0.95))
        learned: dict[str, float] = {}  # concept -> half-life (days), only once learned
        last: dict[str, pd.Timestamp] = {}  # last QUIZ answer (what the app sees)
        exposed: dict[str, pd.Timestamp] = {}  # last time the memory was refreshed (lecture or answer)
        for c in concepts:  # the lecture
            if rng.random() < 1.0 / (1.0 + np.exp(-(cfg.learn_bias + a - difficulty[c]))):
                learned[c] = cfg.h0 * float(np.exp(0.5 * (a - difficulty[c])))
                exposed[c] = start + pd.Timedelta(days=unlock[c], hours=10)
        for day in range(cfg.days):
            if rng.random() > p_study:
                continue
            t = start + pd.Timedelta(days=day, hours=float(rng.uniform(18.0, 23.5)))
            available = [c for c in concepts if unlock[c] <= day]
            seen = [c for c in available if c in last]
            new = [c for c in available if c not in last]
            n_q = int(rng.integers(cfg.questions[0], cfg.questions[1] + 1))
            n_rev = min(len(seen), round(n_q * rng.uniform(0.3, 0.7))) if seen else 0
            if seen and n_rev:
                age = np.array([(t - last[c]).total_seconds() for c in seen])
                w = (age + 3600.0) / (age + 3600.0).sum()  # older topics come back more often
                picks = list(rng.choice(seen, size=n_rev, replace=False, p=w))
            else:
                picks = []
            picks += new[: n_q - len(picks)]
            for c in picks:
                d = difficulty[c]
                if c in learned:
                    gap = (t - exposed[c]).total_seconds() / 86400.0
                    r = true_recall(learned[c], gap)
                else:
                    gap, r = 0.0, 0.0
                p = r * (1.0 - cfg.slip) + (1.0 - r) * cfg.guess
                correct = bool(rng.random() < p)
                if c in learned:
                    if correct:
                        bonus = 1.0 + 0.5 * min(gap / learned[c], 2.0)  # a late but right review counts more
                        learned[c] = min(learned[c] * cfg.growth * bonus / 1.5, 180.0)
                    else:
                        learned[c] = max(learned[c] * 0.5, 0.2)
                elif rng.random() < 1.0 / (1.0 + np.exp(-(cfg.learn_bias + a - d))):
                    learned[c] = cfg.h0 * float(np.exp(0.5 * (a - d)))
                rt = float(np.clip(rng.lognormal(np.log(12.0) - 0.3 * correct, 0.5), 2.0, 120.0))
                rows.append({"user_id": user, "concept_id": c, "timestamp": t.tz_convert("UTC"),
                             "correct": int(correct), "response_time": round(rt, 1)})
                last[c] = exposed[c] = t
                t = t + pd.Timedelta(seconds=rt + float(rng.uniform(5.0, 25.0)))
    events = pd.DataFrame(rows).sort_values("timestamp", kind="stable", ignore_index=True)
    return events, {"difficulty": difficulty, "ability": abilities, "config": cfg}
