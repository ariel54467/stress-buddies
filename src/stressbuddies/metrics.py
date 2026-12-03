"""Evaluation metrics shared by every model.

Forgetting model (Duolingo rows aggregate several answers of one session):
    MAE       mean |p_true - p_pred| per row - the metric of the HLR paper. Careful: MAE rewards
              always predicting ~1.0 because most rows are perfect recall, so we never pick
              models by MAE alone.
    log_loss  binary cross-entropy per individual answer (rows weighted by #answers). Main metric.
    AUC       ranking quality per individual answer: does the model give higher recall to the
              answers that were right?
Knowledge tracing (one row = one answer): AUC (main, as in the DKT papers), accuracy, RMSE, log-loss.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def clip_prob(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, np.float64) - np.asarray(p, np.float64))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2)))


def log_loss(y, p, weight=None) -> float:
    """Binary cross-entropy; `y` may be soft (e.g. the share of correct answers in a session)."""
    y = np.asarray(y, np.float64)
    p = clip_prob(p)
    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.average(ll, weights=weight))


def auc_from_counts(n_correct, n_total, p) -> float:
    """AUC over individual answers when each row holds `n_total` answers, `n_correct` of them right."""
    p = np.asarray(p, np.float64)
    n_correct = np.asarray(n_correct, np.float64)
    n_wrong = np.asarray(n_total, np.float64) - n_correct
    y = np.r_[np.ones(len(p)), np.zeros(len(p))]
    s = np.r_[p, p]
    w = np.r_[n_correct, n_wrong]
    keep = w > 0
    return float(roc_auc_score(y[keep], s[keep], sample_weight=w[keep]))


def recall_metrics(df, p) -> dict[str, float]:
    """Forgetting-model metrics on a Duolingo-format frame (p_recall, session_seen, session_correct)."""
    return {
        "MAE": mae(df["p_recall"], p),
        "log_loss": log_loss(df["p_recall"], p, weight=df["session_seen"]),
        "AUC": auc_from_counts(df["session_correct"], df["session_seen"], p),
    }


def binary_metrics(y, p) -> dict[str, float]:
    """Knowledge-tracing metrics for 0/1 answers."""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "ACC": float(np.mean((p >= 0.5) == (y >= 0.5))),
        "RMSE": rmse(y, p),
        "log_loss": log_loss(y, p),
    }
