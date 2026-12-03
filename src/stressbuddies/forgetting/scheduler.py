"""Turn recall predictions into a review schedule: next review = when predicted recall drops below 90%."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = 0.9
MIN_INTERVAL_DAYS = 10.0 / (24 * 60)  # never ask again sooner than 10 minutes
MAX_INTERVAL_DAYS = 365.0  # "you're fine for a year"
GRID_DAYS = np.geomspace(MIN_INTERVAL_DAYS, MAX_INTERVAL_DAYS, 64)


def days_until_threshold(predict_fn: Callable[[pd.DataFrame], np.ndarray], state: pd.DataFrame,
                         threshold: float = DEFAULT_THRESHOLD, grid: np.ndarray = GRID_DAYS,
                         refine_steps: int = 12, relative: bool = False) -> np.ndarray:
    """Days after the last review at which predicted recall first drops below `threshold`.

    `state` has one row per (user, concept) with the count features; its delta_days column is
    replaced by trial values. Recall must fall with delta_days (true for HLR and for our
    monotone-constrained GBMs), so we scan a log-spaced grid and then bisect.
    Concepts already below the threshold right after a review get MIN_INTERVAL_DAYS
    (= "review soon, this one is shaky"); ones that stay above it for a year get MAX_INTERVAL_DAYS.

    relative=True uses threshold * (recall right after the review) instead of a fixed number, i.e.
    "review when you've lost 10% of what you had". Useful for hard concepts whose recall never
    reaches 90% even right after practice (with the fixed rule they are always due).
    """
    n, g = len(state), len(grid)
    if n == 0:
        return np.zeros(0)
    rep = state.iloc[np.repeat(np.arange(n), g)].reset_index(drop=True)
    rep["delta_days"] = np.tile(grid, n)
    curve = np.asarray(predict_fn(rep)).reshape(n, g)
    if relative:
        threshold = threshold * curve[:, 0]
    threshold = np.broadcast_to(np.asarray(threshold, np.float64), (n,))
    below = curve < threshold[:, None]
    has = below.any(axis=1)
    first = below.argmax(axis=1)

    out = np.full(n, MAX_INTERVAL_DAYS)
    out[has & (first == 0)] = grid[0]
    todo = np.flatnonzero(has & (first > 0))
    if len(todo):
        lo, hi = grid[first[todo] - 1], grid[first[todo]]
        sub = state.iloc[todo].reset_index(drop=True).copy()
        thr = threshold[todo]
        for _ in range(refine_steps):
            mid = np.sqrt(lo * hi)
            sub["delta_days"] = mid
            is_below = np.asarray(predict_fn(sub)) < thr
            hi = np.where(is_below, mid, hi)
            lo = np.where(is_below, lo, mid)
        out[todo] = hi
    return out


def hlr_interval_days(half_life_days, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Closed form for HLR: 2^(-t/h) = threshold  <=>  t = -h * log2(threshold)."""
    return np.clip(-np.asarray(half_life_days, np.float64) * np.log2(threshold),
                   MIN_INTERVAL_DAYS, MAX_INTERVAL_DAYS)
