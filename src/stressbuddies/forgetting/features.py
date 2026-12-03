"""Model inputs for the forgetting model, built from the count columns in stressbuddies.events.

PORTABLE features can be computed from ANY answer log, including Stress Buddies' own
answer_events table, so models trained on them can be served by the API today.
FULL features add Duolingo-only columns (language pair, part of speech) - useful to see how much
extra signal there is, but they do not exist for EECS concepts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stressbuddies.events import RECENT_ANSWERS

PRIOR_STRENGTH = 20.0  # pseudo-answers used to smooth accuracies of users/items with little data

PORTABLE_FEATURES = [
    "delta_days",
    "history_correct",
    "history_wrong",  # (times seen = right + wrong, so it is not a separate input)
    "hist_acc",
    "user_prior_n",
    "user_prior_acc",
    "item_prior_n",
    "item_prior_acc",
    "user_acc_last20",  # accuracy over the user's last 20 answers  } "recent form", added in the
    "user_acc_last100",  # ... and last 100 answers (any concept)   } Phase 1 upgrade (~17% of split gain)
]
# the first served model (Phase 1) used only these; kept for the comparison table
PORTABLE_FEATURES_V1 = PORTABLE_FEATURES[:8]
CATEGORICAL_FEATURES = ["lang", "pos"]
FULL_FEATURES = PORTABLE_FEATURES + CATEGORICAL_FEATURES

# Common-sense shape rules enforced in the boosted trees (+1 = recall may only go up with the
# feature, -1 = only down). Without them the trees made e.g. "2 of 2 right" due in 1 hour but
# "1 of 1 right" due in 6 days.
MONOTONE = {
    "delta_days": -1,  # more time since the last review -> lower recall
    "history_correct": +1,  # one more right answer never hurts
    "history_wrong": -1,
    "hist_acc": +1,
    "user_prior_acc": +1,  # stronger learner
    "item_prior_acc": +1,  # easier item
    "user_acc_last20": +1,  # in better form lately
    "user_acc_last100": +1,
}


def global_accuracy(df: pd.DataFrame) -> float:
    """Share of correct answers (per answer, not per row) - the prior for smoothing."""
    if "session_seen" in df:
        return float(df["session_correct"].sum() / df["session_seen"].sum())
    return float(df["correct"].mean())


RAW_NUMERIC = {"delta_days", "history_seen", "history_correct", "history_wrong", "user_prior_n", "item_prior_n"}
_SMOOTHED = {"user_prior_acc": ("user_prior_c", "user_prior_n"), "item_prior_acc": ("item_prior_c", "item_prior_n"),
             **{f"user_acc_last{k}": (f"user_c_last{k}", f"user_n_last{k}") for k in RECENT_ANSWERS}}


def make_features(df: pd.DataFrame, prior_mean: float, features: list[str] = PORTABLE_FEATURES,
                  strength: float = PRIOR_STRENGTH) -> pd.DataFrame:
    """Return a frame with exactly `features` (float32 numerics + pandas categoricals).

    Columns are computed as NumPy arrays and the frame is built once (building it column by column
    cost ~6 ms per API call, more than the LightGBM prediction itself)."""

    def col(name: str) -> np.ndarray:
        return df[name].to_numpy(np.float64)

    out: dict = {}
    for f in features:
        if f in RAW_NUMERIC:
            out[f] = df[f].to_numpy(np.float32)
        elif f == "hist_acc":  # Laplace-smoothed accuracy on this concept
            out[f] = ((col("history_correct") + 1.0) / (col("history_seen") + 2.0)).astype(np.float32)
        elif f in _SMOOTHED:  # accuracies smoothed toward the global mean
            c, n = _SMOOTHED[f]
            out[f] = ((col(c) + strength * prior_mean) / (col(n) + strength)).astype(np.float32)
        elif f in CATEGORICAL_FEATURES:
            out[f] = df[f].astype("category")
        else:
            raise KeyError(f"unknown feature {f!r}")
    return pd.DataFrame(out, index=df.index)


def monotone_constraints(features: list[str]) -> list[int]:
    return [MONOTONE.get(f, 0) for f in features]
