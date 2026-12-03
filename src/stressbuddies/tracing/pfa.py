"""Baselines for knowledge tracing.

ConceptAverage   predict the concept's average correctness in training ("how hard is this concept")
PFA              Performance Factors Analysis (Pavlik, Cen & Koedinger, 2009), a strong classic:

    logit P(correct) = beta_c + gamma_c * (earlier successes on c) + rho_c * (earlier failures on c)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression


def past_counts(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Earlier successes / failures of the same student on the same concept (aligned to `events`)."""
    ev = events.reset_index(drop=True)
    order = np.lexsort((ev["timestamp"].to_numpy(), ev["user_id"].to_numpy()))
    s = ev.iloc[order]
    g = s.groupby(["user_id", "concept_id"], sort=False)
    n_before = g.cumcount().to_numpy()
    succ_before = (g["correct"].cumsum() - s["correct"]).to_numpy()
    succ, fail = np.empty(len(ev)), np.empty(len(ev))
    succ[order] = succ_before
    fail[order] = n_before - succ_before
    return succ, fail


class ConceptAverage:
    name = "Concept average (baseline)"

    def fit(self, events: pd.DataFrame) -> ConceptAverage:
        self.global_ = float(events["correct"].mean())
        self.by_concept_ = events.groupby("concept_id")["correct"].mean()
        return self

    def predict(self, events: pd.DataFrame) -> np.ndarray:
        return events["concept_id"].map(self.by_concept_).fillna(self.global_).to_numpy(np.float64)


class PFA:
    name = "PFA (logistic regression)"

    def __init__(self, C: float = 1.0):
        self.C = C

    def _design(self, events: pd.DataFrame) -> sparse.csr_matrix:
        succ, fail = past_counts(events)
        idx = events["concept_id"].map(self.index_).fillna(-1).to_numpy(np.int64)
        known = np.flatnonzero(idx >= 0)
        k, cols = len(self.index_), idx[known]
        data = np.r_[np.ones(len(known)), succ[known], fail[known]]
        rows = np.r_[known, known, known]
        cols = np.r_[cols, k + cols, 2 * k + cols]
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(events), 3 * k))

    def fit(self, events: pd.DataFrame) -> PFA:
        self.index_ = {c: i for i, c in enumerate(sorted(events["concept_id"].unique()))}
        self.lr_ = LogisticRegression(C=self.C, max_iter=3000)
        self.lr_.fit(self._design(events), events["correct"].to_numpy())
        return self

    def predict(self, events: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict_proba(self._design(events))[:, 1]
