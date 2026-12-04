"""Phase 4c: a contextual bandit for the coach - learn which study method actually works, in which situation.

The plan: *"replace the rules with a contextual bandit that learns which suggestion actually lifts each
user's mood and scores"*. A bandit can only learn from what was logged, so this module has four parts:

1. logging + exploration (COACH_EXPLORE = epsilon, off by default): with probability epsilon the coach
   suggests a random study method instead of its usual pick. Every study suggestion is logged with the
   probability it had (its *propensity*), so OTHER policies can be scored on the logs later without ever
   running them (inverse propensity scoring, IPS).
2. rewards from the logs, with no extra question to the student: did they start a session within 2 hours
   (>= 3 answers)? did it go at least as well as their recent answers? (+ did their energy go up at the
   next check-in, for students who opted in to mood tracking)
3. the learned policy: one ridge regression per method on the context below (the LinUCB model of Li et al.,
   2010). It can only change WHICH of the five study methods is suggested: support after distress and
   "sleep now" after midnight are never explored, logged or replaced. When served, the optimism bonus is
   off (alpha = 0) so the choice stays reproducible; exploration comes from epsilon, with a known propensity.
4. a gate: the learned policy is served only when, on later logs it was not trained on, its estimated
   reward beats the rules' with a 95% bootstrap interval (by student) above zero.

Context (11 numbers, all from what the coach already uses): bias, mood (5, one-hot; all zero when mood
tracking is off), exam within 3 / 7 days, progress plateau or declining, >= 5 topics fading, late evening
(22:00-05:00).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["flashcards", "pomodoro", "mock_exam", "worked_examples", "feynman"]
MOODS = ["motivated", "okay", "tired", "stressed", "frustrated"]
FEATURES = ["bias", *[f"mood_{m}" for m in MOODS], "exam_3d", "exam_7d", "stuck", "fading_5", "late"]
STUDY_RULES = range(2, 12)  # rule 0 (distress support) and 1 (sleep) are never explored, logged or replaced
CONTEXT_KEYS = ("mood", "days_until_exam", "trend", "fading_concepts", "local_hour")
MODEL_FILE = "coach_bandit.json"
# when the learned policy may overrule the rule's method (LinUCB.choose); caution 0.5 was picked on simulated
# dev seeds 10-12 (0 = trust the point estimate: it overrules ~55% of the rules and loses at beta size)
SWITCH = {"margin": 0.05, "min_n": 20, "caution": 0.5}


def context_vector(ctx: dict) -> np.ndarray:
    """The logged context (CONTEXT_KEYS) -> 11 numbers."""
    mood = ctx.get("mood")
    days = ctx.get("days_until_exam")
    days = None if days is None or pd.isna(days) else float(days)
    hour = ctx.get("local_hour")
    hour = 12 if hour is None or pd.isna(hour) else int(hour)
    fading = ctx.get("fading_concepts")
    fading = 0 if fading is None or pd.isna(fading) else int(fading)
    x = [1.0, *[float(mood == m) for m in MOODS],
         float(days is not None and days <= 3), float(days is not None and days <= 7),
         float(ctx.get("trend") in ("plateau", "declining")), float(fading >= 5),
         float(hour >= 22 or hour < 5)]
    return np.asarray(x, np.float64)


def explore(base: str, epsilon: float, rng: np.random.Generator) -> tuple[str, float, bool]:
    """epsilon-greedy around `base`: (method to suggest, P(that method) under this policy, explored?).
    A random pick can land on `base` itself, so base keeps 1 - eps + eps/k and every other method eps/k."""
    if epsilon <= 0:
        return base, 1.0, False
    k = len(ARMS)
    pick = ARMS[int(rng.integers(k))] if rng.random() < epsilon else base
    return pick, (1 - epsilon + epsilon / k) if pick == base else epsilon / k, pick != base


def seeded_rng(*parts) -> np.random.Generator:
    """A generator fixed by e.g. (user, time): the same request always gets the same draw."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


@dataclass
class LinUCB:
    alpha: float = 0.0  # optimism for methods it knows little about (0 = greedy, as served)
    l2: float = 1.0
    arms: list[str] = field(default_factory=lambda: list(ARMS))
    dim: int = len(FEATURES)

    def __post_init__(self):
        self.A = {a: self.l2 * np.eye(self.dim) for a in self.arms}
        self.b = {a: np.zeros(self.dim) for a in self.arms}
        self.n = dict.fromkeys(self.arms, 0)

    def scores(self, x: np.ndarray) -> dict[str, float]:
        out = {}
        for a in self.arms:
            inv = np.linalg.inv(self.A[a])
            out[a] = float((inv @ self.b[a]) @ x + self.alpha * np.sqrt(x @ inv @ x))
        return out

    def mean_width(self, x: np.ndarray) -> dict[str, tuple[float, float]]:
        """Per method: (predicted reward, uncertainty sqrt(x' A^-1 x)) for this context."""
        out = {}
        for a in self.arms:
            inv = np.linalg.inv(self.A[a])
            out[a] = (float((inv @ self.b[a]) @ x), float(np.sqrt(x @ inv @ x)))
        return out

    def choose(self, x: np.ndarray, fallback: str | None = None, margin: float = 0.0, min_n: int = 0,
               caution: float = 0.0) -> str:
        """The best method. With a fallback (the rule's method) the other methods must earn the switch: their
        predicted reward minus `caution` x their uncertainty must beat the fallback's by more than `margin`,
        and they need at least `min_n` logged suggestions behind them."""
        if fallback not in self.arms:
            s = self.scores(x)
            return max(self.arms, key=lambda a: s[a])
        mw = self.mean_width(x)
        keep = mw[fallback][0]
        cands = {a: m - caution * w for a, (m, w) in mw.items() if a != fallback and self.n[a] >= min_n}
        if not cands:
            return fallback
        best = max(cands, key=lambda a: cands[a])
        return best if cands[best] > keep + margin else fallback

    def update(self, x: np.ndarray, arm: str, reward: float, weight: float = 1.0) -> None:
        self.A[arm] += weight * np.outer(x, x)
        self.b[arm] += weight * reward * x
        self.n[arm] += 1

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "l2": self.l2, "arms": self.arms, "features": FEATURES, "n": self.n,
                "A": {a: self.A[a].tolist() for a in self.arms}, "b": {a: self.b[a].tolist() for a in self.arms}}

    @classmethod
    def from_dict(cls, d: dict) -> LinUCB:
        if d.get("features", FEATURES) != FEATURES:
            raise ValueError("the saved bandit uses other context features")
        m = cls(alpha=d["alpha"], l2=d["l2"], arms=d["arms"])
        m.A = {a: np.asarray(v, np.float64) for a, v in d["A"].items()}
        m.b = {a: np.asarray(v, np.float64) for a, v in d["b"].items()}
        m.n = {a: int(v) for a, v in d["n"].items()}
        return m


# ------------------------------------------------------------------------------------- the served policy
@dataclass
class Decision:
    method: str | None
    propensity: float
    policy: str  # rules | bandit | explore
    base: str | None  # what the rules or the learned policy picked before exploration


@dataclass
class CoachPolicy:
    """What the API asks after the rules have run: keep the rule's method, or another one?"""

    epsilon: float = 0.0
    model: LinUCB | None = None
    switch: dict = field(default_factory=lambda: dict(SWITCH))  # when it may overrule the rules
    info: dict = field(default_factory=dict)

    def decide(self, rule: int, rule_method: str | None, ctx: dict, seed: tuple = ()) -> Decision:
        if rule not in STUDY_RULES or rule_method not in ARMS:
            return Decision(rule_method, 1.0, "rules", rule_method)
        base, policy = rule_method, "rules"
        if self.model is not None:
            pick = self.model.choose(context_vector(ctx), rule_method, **self.switch)
            if pick != rule_method:
                base, policy = pick, "bandit"
        method, p, explored = explore(base, self.epsilon, seeded_rng(*seed))
        return Decision(method, p, "explore" if explored else policy, base)

    @property
    def name(self) -> str:
        who = "learned bandit" if self.model is not None else "rules"
        return who + (f" + {self.epsilon:.0%} exploration" if self.epsilon > 0 else "")

    def save(self, path: Path) -> None:
        if self.model is None:
            raise ValueError("nothing to save: no learned model")
        Path(path).write_text(json.dumps({"model": self.model.to_dict(), "switch": self.switch, "info": self.info},
                                         indent=1), encoding="utf-8")


def load_coach_policy(models_dir: Path, epsilon: float = 0.0, mode: str = "auto") -> CoachPolicy:
    """mode: auto = the learned policy if scripts/coach_bandit.py --serve saved one, else the rules;
    rules = always the rules. epsilon (COACH_EXPLORE) applies either way."""
    epsilon = min(max(float(epsilon), 0.0), 1.0)
    path = Path(models_dir) / MODEL_FILE
    if mode == "rules" or not path.exists():
        return CoachPolicy(epsilon=epsilon)
    d = json.loads(path.read_text(encoding="utf-8"))
    return CoachPolicy(epsilon=epsilon, model=LinUCB.from_dict(d["model"]), switch={**SWITCH, **d.get("switch", {})},
                       info=d.get("info", {}))


# ----------------------------------------------------------------------------------- rewards from the logs
SESSION_WINDOW = pd.Timedelta(hours=2)
MIN_SESSION_ANSWERS = 3
RECENT_ANSWERS = 50
ENERGY_BONUS = 0.25


def _ns(ts) -> np.ndarray:
    return pd.to_datetime(ts, utc=True).to_numpy("datetime64[ns]").astype(np.int64)


def rewards_from_logs(logs: pd.DataFrame, events: pd.DataFrame, checkins: pd.DataFrame | None = None) -> pd.Series:
    """One reward per logged suggestion, from what the student did next:
    0 = no session (>= 3 answers) within 2 hours; 0.5 = a session; 1.0 = a session at least as accurate as
    their last 50 answers before the suggestion (or their first ever); +0.25 if their next check-in (within a
    day) had more energy than their last one before the suggestion (same day). In [0, 1.25]."""
    out = np.zeros(len(logs))
    if not len(logs):
        return pd.Series(out, index=logs.index)
    window, day = SESSION_WINDOW.value, pd.Timedelta(days=1).value
    by_user = {u: (_ns(g["timestamp"]), g["correct"].to_numpy(np.float64))
               for u, g in events.sort_values("timestamp", kind="stable").groupby("user_id")}
    ck = {}
    if checkins is not None and len(checkins):
        ck = {u: (_ns(g["timestamp"]), g["energy"].to_numpy(np.float64))
              for u, g in checkins.sort_values("timestamp", kind="stable").groupby("user_id")}
    users, times = logs["user_id"].to_numpy(), _ns(logs["timestamp"])
    for i, (u, t) in enumerate(zip(users, times, strict=True)):
        if u not in by_user:
            continue
        ts, correct = by_user[u]
        lo, hi = np.searchsorted(ts, t, "left"), np.searchsorted(ts, t + window, "right")
        if hi - lo < MIN_SESSION_ANSWERS:
            continue
        before = correct[max(0, lo - RECENT_ANSWERS):lo]
        better = len(before) == 0 or correct[lo:hi].mean() >= before.mean()
        out[i] = 0.5 + 0.5 * better
        if u in ck:
            cts, energy = ck[u]
            j = np.searchsorted(cts, t, "right")  # check-ins at or before t: [0, j)
            if j and cts[j - 1] >= t - day // 2 and j < len(cts) and cts[j] <= t + day and energy[j] > energy[j - 1]:
                out[i] += ENERGY_BONUS
    return pd.Series(out, index=logs.index)


# ----------------------------------------------------------------- training and scoring on logged data
def contexts(logs: pd.DataFrame) -> np.ndarray:
    return np.stack([context_vector(r) for r in logs[list(CONTEXT_KEYS)].to_dict("records")]) if len(logs) \
        else np.zeros((0, len(FEATURES)))


def fit_bandit(logs: pd.DataFrame, rewards: pd.Series, l2: float = 1.0) -> LinUCB:
    """One ridge regression per method on the suggestions where that method was shown. Plain (not IPS-weighted):
    the logging policy only changes WHICH contexts each method was tried in, which a per-method model of
    reward given context does not mind if it fits; weighting by 1/propensity would mostly add noise."""
    model = LinUCB(alpha=0.0, l2=l2)
    for x, arm, r in zip(contexts(logs), logs["method"], rewards.to_numpy(), strict=True):
        if arm in ARMS:
            model.update(x, arm, float(r))
    return model


def policy_actions(logs: pd.DataFrame, model: LinUCB | None, switch: dict | None = None) -> np.ndarray:
    """What a policy would have suggested for each logged context: the rules (model=None) or the learned one."""
    rule = logs["rule_method"].to_numpy()
    if model is None:
        return rule
    sw = SWITCH if switch is None else switch
    return np.array([model.choose(x, r, **sw) for x, r in zip(contexts(logs), rule, strict=True)], object)


def snips(actions: np.ndarray, logs: pd.DataFrame, rewards: np.ndarray) -> float:
    """Self-normalised IPS: the reward a policy would have earned, from the logged suggestions it agrees with,
    each weighted by 1 / P(it was logged). Unbiased IPS divides by n instead; this has far less variance."""
    return _snips(actions, logs["method"].to_numpy(), logs["propensity"].to_numpy(np.float64), rewards)


def _snips(actions, method, propensity, rewards) -> float:
    w = (actions == method) / propensity
    return float(np.sum(w * rewards) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def compare_policies(logs: pd.DataFrame, rewards: pd.Series, model: LinUCB, n_boot: int = 1000, seed: int = 0,
                     switch: dict | None = None) -> dict:
    """Rules vs the learned policy on logs it was NOT trained on. 95% interval of the difference from a
    bootstrap over students (one student's suggestions are not independent of each other)."""
    r = rewards.to_numpy(np.float64)
    method, prop = logs["method"].to_numpy(), logs["propensity"].to_numpy(np.float64)
    a_rules = policy_actions(logs, None)
    a_bandit = policy_actions(logs, model, switch)
    users = logs["user_id"].to_numpy()
    uniq = np.unique(users)
    rows = [np.flatnonzero(users == u) for u in uniq]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot if len(uniq) else 0):
        idx = np.concatenate([rows[i] for i in rng.integers(len(uniq), size=len(uniq))])
        diffs.append(_snips(a_bandit[idx], method[idx], prop[idx], r[idx])
                     - _snips(a_rules[idx], method[idx], prop[idx], r[idx]))
    diffs = np.asarray(diffs)
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5]) if len(diffs) else (float("nan"), float("nan"))
    v_rules, v_bandit = _snips(a_rules, method, prop, r), _snips(a_bandit, method, prop, r)
    n_explored = int((method != logs["rule_method"].to_numpy()).sum())
    return {"n_logs": len(logs), "n_students": len(uniq), "n_explored": n_explored,
            "rules": v_rules, "bandit": v_bandit, "gain": v_bandit - v_rules, "gain_low": float(lo),
            "gain_high": float(hi), "share_changed": float(np.mean(a_bandit != a_rules)) if len(logs) else 0.0,
            "logged_mean": float(r.mean()) if len(r) else float("nan")}


def method_values(logs: pd.DataFrame, rewards: pd.Series) -> pd.DataFrame:
    """For each method: how many times it was suggested, the plain average reward (biased: each method was
    suggested in different situations) and the IPS estimate of 'always suggest this method'."""
    r = rewards.to_numpy(np.float64)
    method, prop = logs["method"].to_numpy(), logs["propensity"].to_numpy(np.float64)
    out = []
    for a in ARMS:
        shown = method == a
        out.append({"method": a, "suggested": int(shown.sum()),
                    "plain_mean": float(r[shown].mean()) if shown.any() else float("nan"),
                    "ips_always": _snips(np.full(len(logs), a, object), method, prop, r)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- the gate
# min_gain: an estimated +0.01 reward per suggestion (~2% of the rules' 0.475 in the dry run) is the smallest
# change worth switching the coach for. Added after the dry run's one false alarm (+0.0004 estimated, interval
# just above 0) - see reports/phase4c_bandit_coach.md
GATE = {"min_logs": 1000, "min_explored": 150, "min_gain": 0.01}


def serve_gate(n_logs: int, n_explored: int, result: dict, simulated: bool) -> list[str]:
    """Why the learned policy must NOT be served (empty list = it may be)."""
    no = []
    if simulated:
        no.append("simulated students: a policy learned on made-up students never reaches real ones")
    if n_logs < GATE["min_logs"]:
        no.append(f"only {n_logs} logged suggestions (needs {GATE['min_logs']})")
    if n_explored < GATE["min_explored"]:
        no.append(f"only {n_explored} explored suggestions (needs {GATE['min_explored']}; set COACH_EXPLORE)")
    if not result["gain_low"] > 0:
        no.append(f"not clearly better than the rules on the later logs: {result['gain']:+.3f} reward, 95% "
                  f"interval [{result['gain_low']:+.3f}, {result['gain_high']:+.3f}]")
    elif result["gain"] < GATE["min_gain"]:
        no.append(f"better, but by too little to be worth switching: {result['gain']:+.4f} reward per suggestion "
                  f"(needs {GATE['min_gain']:+.2f})")
    return no
