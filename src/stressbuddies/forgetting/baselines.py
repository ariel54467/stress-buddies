"""M2 baselines for P(still remember).

    MeanBaseline      "always predict the average"
    ForgettingCurve   one global exponential-decay curve p = a * 2^(-delta/h) (2 numbers for everyone)
    Leitner           classic flash-card box system, half-life h = 2^(right - wrong)   (HLR paper)
    Pimsleur          fixed graduated-interval schedule, h = 2^(2.35*seen - 16.46)      (HLR paper)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from stressbuddies.metrics import clip_prob, log_loss

MIN_HALF_LIFE = 15.0 / (24 * 60)  # 15 minutes, in days (same bounds as the HLR paper)
MAX_HALF_LIFE = 274.0  # ~9 months


def recall_from_half_life(delta_days, half_life) -> np.ndarray:
    h = np.clip(np.asarray(half_life, np.float64), MIN_HALF_LIFE, MAX_HALF_LIFE)
    return clip_prob(2.0 ** (-np.asarray(delta_days, np.float64) / h))


class MeanBaseline:
    name = "Always predict the average"

    def fit(self, df: pd.DataFrame) -> MeanBaseline:
        self.p_ = float(df["p_recall"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.p_)


class ForgettingCurve:
    name = "Global forgetting curve a*2^(-t/h)"

    def fit(self, df: pd.DataFrame, max_rows: int = 2_000_000, seed: int = 0) -> ForgettingCurve:
        if len(df) > max_rows:
            df = df.sample(max_rows, random_state=seed)
        t = df["delta_days"].to_numpy(np.float64)
        y = df["p_recall"].to_numpy(np.float64)
        w = df["session_seen"].to_numpy(np.float64)

        def loss(params):
            a = 1.0 / (1.0 + np.exp(-params[0]))
            return log_loss(y, a * 2.0 ** (-t / np.exp(params[1])), weight=w)

        res = minimize(loss, x0=[2.0, np.log(30.0)], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
        self.a_ = float(1.0 / (1.0 + np.exp(-res.x[0])))
        self.half_life_ = float(np.exp(res.x[1]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        t = df["delta_days"].to_numpy(np.float64)
        return clip_prob(self.a_ * 2.0 ** (-t / self.half_life_))


class Leitner:
    name = "Leitner system"

    def fit(self, df: pd.DataFrame) -> Leitner:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        boxes = df["history_correct"].to_numpy(np.float64) - df["history_wrong"].to_numpy(np.float64)
        h = 2.0 ** np.clip(boxes, -20.0, 20.0)  # clipped to [15 min, 274 days] anyway
        return recall_from_half_life(df["delta_days"], h)


class Pimsleur:
    name = "Pimsleur method"

    def fit(self, df: pd.DataFrame) -> Pimsleur:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        exponent = 2.35 * df["history_seen"].to_numpy(np.float64) - 16.46
        h = 2.0 ** np.minimum(exponent, 20.0)  # anything above 2^20 days is clipped to 274 days anyway
        return recall_from_half_life(df["delta_days"], h)
