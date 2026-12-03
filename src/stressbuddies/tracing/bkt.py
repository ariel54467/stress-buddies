"""Bayesian Knowledge Tracing (Corbett & Anderson, 1995), written from scratch with NumPy.

For every (student, concept) BKT tracks one hidden fact: does the student know it yet?
Four numbers per concept:

    prior  P(L0)  already knows it before the first try
    learn  P(T)   goes from "not yet" to "knows it" after a practice opportunity
    guess  P(G)   answers right without knowing
    slip   P(S)   answers wrong despite knowing

After each answer, update P(know) with Bayes' rule, then add the chance of learning:

    right:  P(L | obs) = P(L)(1-S) / [P(L)(1-S) + (1-P(L)) G]
    wrong:  P(L | obs) = P(L) S    / [P(L) S    + (1-P(L)) (1-G)]
    next:   P(L) = P(L | obs) + (1 - P(L | obs)) T
    P(next answer right) = P(L)(1-S) + (1-P(L)) G

Parameters are fitted per concept with Expectation-Maximisation (Baum-Welch), vectorised over
students and grouped by sequence length. Guess and slip are capped at 0.3 (standard practice that
avoids "degenerate" fits where the model thinks students know things they keep getting wrong), and
learn at 0.3: without that cap EM sometimes explains a concept as "everyone learns it after one try"
(learn ~ 0.95), so mastery would jump to 96% after a WRONG first answer. On ASSISTments the cap
leaves AUC unchanged (0.7142 -> 0.7143).

NEW concepts (every EECS concept in the app) use one parameter set fitted on all concepts pooled,
with the classic slip <= 0.1 bound (looser bounds called a student with 7/14 right "mastered").
PersonalPrior then sets the starting P(know) from the student's accuracy on OTHER concepts and how
classmates did on this one. On ASSISTments, treating every test concept as new, that lifts AUC from
0.676 (same start for everyone) to 0.704. The start is capped at 0.85, so "mastered" (>= 0.95)
still needs at least two right answers on the concept itself.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from stressbuddies.events import prior_counts

EPS = 1e-4
MASTERY_THRESHOLD = 0.95  # classic BKT definition of "mastered"


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


@dataclass(frozen=True)
class PersonalPrior:
    """Starting P(know) for a concept the model has no fitted parameters for.

    logit(start) = logit(base prior) + b_user * (logit(student accuracy elsewhere) - logit(m))
                                     + b_item * (logit(classmates' accuracy here)   - logit(m))
    Accuracies are smoothed toward m (the population accuracy) with `smoothing` pseudo-answers, so
    an average student on an average concept starts exactly at the base prior.
    """

    b_user: float = 3.0
    b_item: float = 4.0
    cap: float = 0.85
    floor: float = 0.01
    smoothing: float = 10.0
    population_accuracy: float = 0.658

    def start(self, base_prior: float, user_n: float, user_c: float, item_n: float, item_c: float,
              population_accuracy: float | None = None) -> float:
        m = population_accuracy or self.population_accuracy
        k = self.smoothing
        ability = (user_c + k * m) / (user_n + k)
        easiness = (item_c + k * m) / (item_n + k)
        z = (_logit(base_prior) + self.b_user * (_logit(ability) - _logit(m))
             + self.b_item * (_logit(easiness) - _logit(m)))
        return float(np.clip(1.0 / (1.0 + np.exp(-z)), self.floor, self.cap))


@dataclass(frozen=True)
class BKTParams:
    prior: float = 0.4
    learn: float = 0.1
    guess: float = 0.2
    slip: float = 0.1

    def p_correct(self, p_know):
        return p_know * (1.0 - self.slip) + (1.0 - p_know) * self.guess

    def update(self, p_know, correct):
        """P(know) before the next opportunity, given P(know) before this one and the answer."""
        right = p_know * (1.0 - self.slip) / (p_know * (1.0 - self.slip) + (1.0 - p_know) * self.guess)
        wrong = p_know * self.slip / (p_know * self.slip + (1.0 - p_know) * (1.0 - self.guess))
        post = np.where(np.asarray(correct) == 1, right, wrong)
        return post + (1.0 - post) * self.learn


def _pad(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    T = max(len(s) for s in seqs)
    obs = np.full((len(seqs), T), -1, np.int8)
    for i, s in enumerate(seqs):
        obs[i, :len(s)] = s
    return obs, obs >= 0


def _length_buckets(seqs: list[np.ndarray], edges=(4, 16, 64, 256)) -> list[list[np.ndarray]]:
    lens = np.array([len(s) for s in seqs])
    bounds = [0, *edges, np.inf]
    out = []
    for lo, hi in pairwise(bounds):
        idx = np.flatnonzero((lens > lo) & (lens <= hi))
        if len(idx):
            out.append([seqs[i] for i in idx])
    return out


def _e_step(obs: np.ndarray, M: np.ndarray, p: BKTParams) -> np.ndarray:
    """Forward-backward on a padded batch. Returns sufficient statistics + log-likelihood."""
    N, T = obs.shape
    e_k = np.where(obs == 1, 1.0 - p.slip, np.where(obs == 0, p.slip, 1.0))  # P(obs | knows)
    e_u = np.where(obs == 1, p.guess, np.where(obs == 0, 1.0 - p.guess, 1.0))  # P(obs | not yet)
    a_k = np.empty((N, T))
    c = np.empty((N, T))
    pk = np.full(N, p.prior)
    for t in range(T):  # forward pass, normalised: a_k[:, t] = P(knows at t | obs up to t)
        fk = pk * e_k[:, t]
        fu = (1.0 - pk) * e_u[:, t]
        c[:, t] = fk + fu
        a_k[:, t] = fk / c[:, t]
        pk = a_k[:, t] + (1.0 - a_k[:, t]) * p.learn
    a_u = 1.0 - a_k
    b_k = np.ones((N, T))
    b_u = np.ones((N, T))
    for t in range(T - 2, -1, -1):  # backward pass (padding has emission 1 -> stays neutral)
        nk = e_k[:, t + 1] * b_k[:, t + 1] / c[:, t + 1]
        nu = e_u[:, t + 1] * b_u[:, t + 1] / c[:, t + 1]
        b_k[:, t] = nk
        b_u[:, t] = p.learn * nk + (1.0 - p.learn) * nu
    g_k = a_k * b_k * M
    g_u = a_u * b_u * M
    xi = a_u[:, :-1] * p.learn * e_k[:, 1:] * b_k[:, 1:] / c[:, 1:] * M[:, 1:]
    return np.array([
        g_k[:, 0].sum(), N,                          # prior
        xi.sum(), (g_u[:, :-1] * M[:, 1:]).sum(),    # learn
        (g_u * (obs == 1)).sum(), g_u.sum(),           # guess
        (g_k * (obs == 0)).sum(), g_k.sum(),           # slip
        np.log(c).sum(),                             # log-likelihood (padding contributes log 1 = 0)
    ])


def fit_concept(seqs: list[np.ndarray], init: BKTParams = BKTParams(), max_iter: int = 200,
                tol: float = 1e-6, max_guess: float = 0.3, max_slip: float = 0.3,
                max_learn: float = 0.3) -> tuple[BKTParams, float]:
    batches = [_pad(b) for b in _length_buckets(seqs)]
    p, prev = init, -np.inf
    for _ in range(max_iter):
        s = sum(_e_step(obs, M, p) for obs, M in batches)
        ll = s[8]
        p = BKTParams(
            prior=float(np.clip(s[0] / s[1], EPS, 1 - EPS)),
            learn=float(np.clip(s[2] / max(s[3], 1e-12), EPS, max_learn)),
            guess=float(np.clip(s[4] / max(s[5], 1e-12), EPS, max_guess)),
            slip=float(np.clip(s[6] / max(s[7], 1e-12), EPS, max_slip)),
        )
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    return p, float(ll)


def _sequences(events: pd.DataFrame):
    """Yield (concept, list of answer arrays, list of row-position arrays) - one array per student."""
    ev = events.reset_index(drop=True)
    order = np.lexsort((ev["timestamp"].to_numpy(), ev["user_id"].to_numpy(),
                        ev["concept_id"].astype(str).to_numpy()))
    concept = ev["concept_id"].astype(str).to_numpy()[order]
    user = ev["user_id"].to_numpy()[order]
    correct = ev["correct"].to_numpy(np.int8)[order]
    starts = np.flatnonzero(np.r_[True, (concept[1:] != concept[:-1]) | (user[1:] != user[:-1])])
    ends = np.r_[starts[1:], len(order)]
    by_concept: dict[str, tuple[list, list]] = {}
    for s, e in zip(starts, ends, strict=True):
        seqs, rows = by_concept.setdefault(concept[s], ([], []))
        seqs.append(correct[s:e])
        rows.append(order[s:e])
    for c, (seqs, rows) in by_concept.items():
        yield c, seqs, rows


def _replay(params: BKTParams, seqs: list[np.ndarray], start: np.ndarray) -> np.ndarray:
    """P(correct) before every answer of every sequence (padded [n_seqs, T])."""
    obs, M = _pad(seqs)
    pk = np.asarray(start, np.float64)
    pred = np.empty(obs.shape)
    for t in range(obs.shape[1]):
        pred[:, t] = params.p_correct(pk)
        pk = np.where(M[:, t], params.update(pk, obs[:, t]), pk)
    return pred


class BKT:
    """Per-concept BKT. fit() on an event log, predict() P(correct) for every answer before it's seen."""

    name = "BKT (ours, EM)"

    def __init__(self, max_iter: int = 200, max_guess: float = 0.3, max_slip: float = 0.3,
                 max_learn: float = 0.3, default_max_slip: float = 0.1):
        self.max_iter, self.max_guess, self.max_slip = max_iter, max_guess, max_slip
        self.max_learn, self.default_max_slip = max_learn, default_max_slip
        self.params: dict[str, BKTParams] = {}
        self.default = BKTParams()
        self.default_source = "built-in BKTParams()"
        self.personal: PersonalPrior | None = None

    def fit(self, events: pd.DataFrame) -> BKT:
        self.n_students_: dict[str, int] = {}
        pooled = []
        for concept, seqs, _ in _sequences(events):
            self.params[concept], _ = fit_concept(seqs, max_iter=self.max_iter,
                                                  max_guess=self.max_guess, max_slip=self.max_slip,
                                                  max_learn=self.max_learn)
            self.n_students_[concept] = len(seqs)
            pooled.extend(seqs)
        # one parameter set for concepts we know nothing about: all concepts pooled, conservative slip
        self.default, _ = fit_concept(pooled, max_iter=self.max_iter, max_guess=self.max_guess,
                                      max_slip=self.default_max_slip, max_learn=self.max_learn)
        self.default_source = (f"all {len(self.params)} concepts pooled "
                               f"(slip <= {self.default_max_slip}, learn <= {self.max_learn})")
        return self

    def params_for(self, concept: str) -> tuple[BKTParams, str]:
        if concept in self.params:
            return self.params[concept], "concept"
        return self.default, "default"

    def predict(self, events: pd.DataFrame) -> np.ndarray:
        """P(correct) for each row, using only that student's EARLIER answers on the same concept."""
        out = np.empty(len(events))
        for concept, seqs, rows in _sequences(events):
            p, _ = self.params_for(concept)
            pred = _replay(p, seqs, np.full(len(seqs), p.prior))
            for i, r in enumerate(rows):
                out[r] = pred[i, :len(r)]
        return out

    def predict_as_new_concepts(self, events: pd.DataFrame, classmates: pd.DataFrame,
                                personal: PersonalPrior | None = None) -> np.ndarray:
        """Like predict(), but pretend EVERY concept is new (the app's situation for EECS concepts):
        default parameters everywhere; with `personal`, each sequence starts from the student's accuracy
        on earlier answers (other concepts) and `classmates`' accuracy on that concept."""
        p = self.default
        m = float(classmates["correct"].mean()) if personal is not None else None
        if personal is not None:
            ev = events.reset_index(drop=True)
            un, uc = prior_counts(ev["user_id"].to_numpy(), ev["timestamp"].to_numpy(),
                                  np.ones(len(ev), np.int64), ev["correct"].to_numpy(np.int64))
            stats = classmates.groupby("concept_id")["correct"].agg(["size", "sum"])
        out = np.empty(len(events))
        for concept, seqs, rows in _sequences(events):
            if personal is None:
                start = np.full(len(seqs), p.prior)
            else:
                n_c, c_c = stats.loc[concept] if concept in stats.index else (0, 0)
                start = np.array([personal.start(p.prior, un[r[0]], uc[r[0]], n_c, c_c, m) for r in rows])
            pred = _replay(p, seqs, start)
            for i, r in enumerate(rows):
                out[r] = pred[i, :len(r)]
        return out

    def mastery(self, answers, concept: str | None = None, start: float | None = None) -> tuple[float, np.ndarray]:
        """P(know) after a list of 0/1 answers (oldest first); also returns the whole trajectory.
        `start` overrides the parameter set's prior (e.g. a PersonalPrior start for a new concept)."""
        p, _ = self.params_for(concept) if concept is not None else (self.default, "default")
        s, g, learn = float(p.slip), float(p.guess), float(p.learn)
        pk = p.prior if start is None else float(start)
        traj = [pk]
        for a in answers:  # plain floats: ~20x faster than NumPy on single numbers (API hot path)
            if int(a) == 1:
                post = pk * (1 - s) / (pk * (1 - s) + (1 - pk) * g)
            else:
                post = pk * s / (pk * s + (1 - pk) * (1 - g))
            pk = post + (1 - post) * learn
            traj.append(pk)
        return pk, np.array(traj)

    # ----- persistence ----------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"default": asdict(self.default), "default_source": self.default_source,
                "personal_prior": None if self.personal is None else asdict(self.personal),
                "concepts": {c: asdict(p) for c, p in self.params.items()},
                "max_guess": self.max_guess, "max_slip": self.max_slip, "max_learn": self.max_learn,
                "default_max_slip": self.default_max_slip}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path) -> BKT:
        d = json.loads(Path(path).read_text())
        m = cls(max_guess=d.get("max_guess", 0.3), max_slip=d.get("max_slip", 0.3),
                max_learn=d.get("max_learn", 0.3), default_max_slip=d.get("default_max_slip", 0.1))
        m.default = BKTParams(**d["default"])
        m.default_source = d.get("default_source", "unknown")
        m.params = {c: BKTParams(**p) for c, p in d["concepts"].items()}
        if d.get("personal_prior"):
            m.personal = PersonalPrior(**d["personal_prior"])
        return m


def tune_personal_prior(bkt: BKT, val: pd.DataFrame, classmates: pd.DataFrame,
                        grid=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0), cap: float = 0.85) -> tuple[PersonalPrior, float]:
    """Pick b_user / b_item by AUC on validation students (classmates = OTHER students' answers)."""
    from sklearn.metrics import roc_auc_score

    first = val.reset_index(drop=True).sort_values(["user_id", "timestamp"]).groupby("user_id").head(1).index
    scored = np.ones(len(val), bool)
    scored[first] = False  # same rows as everywhere else: all answers but each student's first
    y = val["correct"].to_numpy()[scored]
    best = None
    for bu in grid:
        for bi in grid:
            pp = PersonalPrior(b_user=bu, b_item=bi, cap=cap,
                               population_accuracy=float(classmates["correct"].mean()))
            auc = roc_auc_score(y, bkt.predict_as_new_concepts(val, classmates, pp)[scored])
            if best is None or auc > best[1]:
                best = (pp, auc)
    return best
