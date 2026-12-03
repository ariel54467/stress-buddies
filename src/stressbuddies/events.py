"""The Stress Buddies answer-event log and the features the forgetting model reads from it.

Every answer the app sees is stored in the SAME shape as the public datasets:

    user_id, concept_id, timestamp, correct, response_time

From that log we compute "memory state" features for a (user, concept) pair at a moment in time.
They mean exactly what the Duolingo columns mean, so a model trained on Duolingo can be served on
our own data today, and retrained on our own data later (Phase 4):

    delta_days        days since the user last answered this concept
    history_seen      earlier answers of this user on this concept
    history_correct   ... of which correct
    history_wrong     ... of which wrong
    user_prior_n/c    all earlier answers of this user (any concept) / correct ones
    item_prior_n/c    all earlier answers on this concept (any user) / correct ones
    user_n/c_last20   the user's last 20 (and 100) answers, any concept / correct ones ("recent form")
    user_n/c_last100

Recent form is counted in ANSWERS, not days: between two answers nothing changes except the time
since the last review, so predicted recall can only fall while you wait. (A first version used the
last 1 / 7 days; then a weak student's bad answers "expired" and recall went UP after two idle
months. The answer-count version scores the same on Duolingo.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["user_id", "concept_id", "timestamp", "correct", "response_time"]
RECENT_ANSWERS = (20, 100)
RECENT_FEATURES = [f"user_{x}_last{k}" for k in RECENT_ANSWERS for x in ("n", "c")]
COUNT_FEATURES = [
    "delta_days", "history_seen", "history_correct", "history_wrong",
    "user_prior_n", "user_prior_c", "item_prior_n", "item_prior_c", *RECENT_FEATURES,
]
SECONDS_PER_DAY = 86_400.0


def prior_counts(key, ts, n, c) -> tuple[np.ndarray, np.ndarray]:
    """For every row: totals of (n, c) over rows with the same key and a STRICTLY earlier timestamp.

    Rows sharing (key, timestamp) - e.g. answers logged in the same second - do not see each other.
    """
    g = pd.DataFrame({"k": np.asarray(key), "t": np.asarray(ts),
                      "n": np.asarray(n, dtype=np.int64), "c": np.asarray(c, dtype=np.int64)})
    agg = g.groupby(["k", "t"], sort=True).agg(n=("n", "sum"), c=("c", "sum"))
    prior = (agg.groupby(level=0).cumsum() - agg).reset_index()
    merged = g[["k", "t"]].merge(prior, on=["k", "t"], how="left")
    return merged["n"].to_numpy(np.int64), merged["c"].to_numpy(np.int64)


def last_k_counts(key, ts, n, c, k: int) -> tuple[np.ndarray, np.ndarray]:
    """For every row: totals of (n, c) over the most recent STRICTLY earlier rows of the same key that
    together hold at least k answers (whole rows; all earlier rows if the key has fewer than k answers).

    Like prior_counts, rows sharing (key, timestamp) do not see each other. Vectorised: sort by
    (key, time), take cumulative sums, and find each window's start with one binary search.
    """
    codes = pd.factorize(np.asarray(key))[0]
    t = np.asarray(ts, dtype=np.float64)
    m = len(t)
    order = np.lexsort((t, codes))
    codes_o, t_o, idx = codes[order], t[order], np.arange(m)
    new_key = np.r_[True, codes_o[1:] != codes_o[:-1]] if m else np.zeros(0, bool)
    new_time = new_key | np.r_[True, t_o[1:] != t_o[:-1]] if m else np.zeros(0, bool)
    key_start = np.maximum.accumulate(np.where(new_key, idx, 0)) if m else idx
    hi = np.maximum.accumulate(np.where(new_time, idx, 0)) if m else idx  # rows before hi are earlier
    cn = np.r_[0, np.cumsum(np.asarray(n, np.int64)[order])]
    cc = np.r_[0, np.cumsum(np.asarray(c, np.int64)[order])]
    lo = np.maximum(np.searchsorted(cn, cn[hi] - k, side="right") - 1, key_start)
    out_n, out_c = np.empty(m, np.int64), np.empty(m, np.int64)
    out_n[order] = cn[hi] - cn[lo]
    out_c[order] = cc[hi] - cc[lo]
    return out_n, out_c


def _to_seconds(ts: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(ts):
        ts = pd.to_datetime(ts, utc=True)
        return (ts - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(np.float64)
    return ts.to_numpy(np.float64)


def training_rows(events: pd.DataFrame) -> pd.DataFrame:
    """Turn an answer log into forgetting-model training rows (used for retraining in Phase 4).

    One row per answer that has an EARLIER answer by the same user on the same concept (a review).
    Features use only the past; the label `correct` is the answer itself.
    """
    ev = events.copy()
    ev["_t"] = _to_seconds(ev["timestamp"])
    ev = ev.sort_values(["_t"], kind="stable", ignore_index=True)
    ones = np.ones(len(ev), dtype=np.int64)
    corr = ev["correct"].astype(np.int64).to_numpy()
    pair = ev["user_id"].astype(str) + "\x1f" + ev["concept_id"].astype(str)

    hist_n, hist_c = prior_counts(pair.to_numpy(), ev["_t"].to_numpy(), ones, corr)
    user_n, user_c = prior_counts(ev["user_id"].astype(str).to_numpy(), ev["_t"].to_numpy(), ones, corr)
    item_n, item_c = prior_counts(ev["concept_id"].astype(str).to_numpy(), ev["_t"].to_numpy(), ones, corr)
    recent = {}
    for k in RECENT_ANSWERS:
        recent[f"user_n_last{k}"], recent[f"user_c_last{k}"] = last_k_counts(
            ev["user_id"].astype(str).to_numpy(), ev["_t"].to_numpy(), ones, corr, k)

    # time of the previous answer on the same (user, concept) at a STRICTLY earlier timestamp:
    # take the distinct (pair, time) values, shift by one within the pair, map back to every row
    times = pd.DataFrame({"k": pair.to_numpy(), "t": ev["_t"].to_numpy()})
    distinct = times.drop_duplicates().sort_values(["k", "t"], kind="stable")
    distinct["prev_t"] = distinct.groupby("k")["t"].shift()
    last_t = times.merge(distinct, on=["k", "t"], how="left")["prev_t"].to_numpy()
    out = pd.DataFrame(
        {
            "user_id": ev["user_id"],
            "concept_id": ev["concept_id"],
            "timestamp": ev["timestamp"],
            "delta_days": (ev["_t"] - last_t) / SECONDS_PER_DAY,
            "history_seen": hist_n,
            "history_correct": hist_c,
            "history_wrong": hist_n - hist_c,
            "user_prior_n": user_n,
            "user_prior_c": user_c,
            "item_prior_n": item_n,
            "item_prior_c": item_c,
            **recent,
            "correct": ev["correct"].astype(np.int8),
        }
    )
    return out[out["history_seen"] > 0].reset_index(drop=True)


def concept_state(user_events: pd.DataFrame, item_stats: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """Memory-state features of every concept one user has answered, as of time `at`.

    user_events: this user's answers up to `at` (concept_id, timestamp, correct)
    item_stats:  per-concept totals over ALL users up to `at` (concept_id, n, c)
    Returns one row per concept (index = concept_id) with COUNT_FEATURES + last_review.
    """
    if user_events.empty:
        return pd.DataFrame(columns=[*COUNT_FEATURES, "last_review"])
    at = pd.Timestamp(at)
    at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
    ts = pd.to_datetime(user_events["timestamp"], utc=True).reset_index(drop=True)
    secs = _to_seconds(ts)
    # plain NumPy instead of a pandas groupby: same numbers, ~10x less overhead per API call
    concepts, inv = np.unique(user_events["concept_id"].astype(str).to_numpy(), return_inverse=True)
    correct = user_events["correct"].to_numpy(np.int64)
    order = np.argsort(secs, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    last_rank = np.full(len(concepts), -1, np.int64)
    np.maximum.at(last_rank, inv, rank)
    last_review = ts.iloc[order[last_rank]].reset_index(drop=True)
    seen = np.bincount(inv, minlength=len(concepts))
    right = np.bincount(inv, weights=correct, minlength=len(concepts)).astype(np.int64)
    in_time_order = correct[order]
    cols = {
        "delta_days": ((at - last_review).dt.total_seconds() / SECONDS_PER_DAY).to_numpy(),
        "history_seen": seen,
        "history_correct": right,
        "history_wrong": seen - right,
        "user_prior_n": len(correct),
        "user_prior_c": int(correct.sum()),
    }
    if len(item_stats):
        stats = item_stats.set_index("concept_id").reindex(concepts)
        cols["item_prior_n"] = stats["n"].fillna(0).to_numpy(np.int64)
        cols["item_prior_c"] = stats["c"].fillna(0).to_numpy(np.int64)
    else:
        cols["item_prior_n"] = cols["item_prior_c"] = 0
    for k in RECENT_ANSWERS:  # recent form: the user's last k answers (any concept)
        cols[f"user_n_last{k}"] = int(min(k, len(in_time_order)))
        cols[f"user_c_last{k}"] = int(in_time_order[-k:].sum())
    cols["last_review"] = last_review.array  # keeps the UTC datetime type
    state = pd.DataFrame(cols, index=pd.Index(concepts, name="concept_id"))
    return state[[*COUNT_FEATURES, "last_review"]]
