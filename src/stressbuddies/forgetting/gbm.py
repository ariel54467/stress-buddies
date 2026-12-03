"""M3: gradient-boosted trees for P(still remember): LightGBM (CPU) and XGBoost (GPU if available).

Both use soft labels (the share of correct answers in a session) with a cross-entropy objective and
a monotone constraint: predicted recall never goes UP when the time since the last review grows.
That keeps the forgetting curves sensible and lets the scheduler search for the 90% crossing.

Rows are weighted by the number of answers they hold (session_seen), so training minimises exactly
the metric we report: log-loss per answer. (Unweighted, a row with 1 answer counted as much as a
row with 20; weighting alone lowered test log-loss 0.3013 -> 0.3008.)
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from stressbuddies.forgetting.features import monotone_constraints

LGB_PARAMS = {
    "objective": "cross_entropy",
    "metric": "cross_entropy",
    "learning_rate": 0.1,
    "num_leaves": 127,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "monotone_constraints_method": "intermediate",
    "verbose": -1,
    "seed": 0,
}

XGB_PARAMS = {
    "objective": "reg:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "eta": 0.1,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
    "max_cat_to_onehot": 1,
    "seed": 0,
}


def _weights(w):
    return None if w is None else np.asarray(w, np.float32)


def train_lightgbm(X_tr: pd.DataFrame, y_tr, X_va: pd.DataFrame, y_va, rounds: int = 1500,
                   early_stopping: int = 50, params: dict | None = None,
                   log_every: int = 100, w_tr=None, w_va=None) -> lgb.Booster:
    p = {**LGB_PARAMS, **(params or {}), "monotone_constraints": monotone_constraints(list(X_tr.columns))}
    dtr = lgb.Dataset(X_tr, label=np.asarray(y_tr, np.float32), weight=_weights(w_tr), free_raw_data=True)
    dva = lgb.Dataset(X_va, label=np.asarray(y_va, np.float32), weight=_weights(w_va), reference=dtr)
    return lgb.train(
        p, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(log_every)],
    )


class XGBRecallModel:
    """Thin wrapper so XGBoost predicts straight from a pandas frame (with categoricals)."""

    def __init__(self, booster: xgb.Booster):
        self.booster = booster

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        d = xgb.DMatrix(X, enable_categorical=True)
        return self.booster.predict(d, iteration_range=(0, self.booster.best_iteration + 1))


def train_xgboost(X_tr: pd.DataFrame, y_tr, X_va: pd.DataFrame, y_va, rounds: int = 1500,
                  early_stopping: int = 50, device: str = "cuda", log_every: int = 100,
                  w_tr=None, w_va=None) -> XGBRecallModel:
    cons = monotone_constraints(list(X_tr.columns))
    params = {**XGB_PARAMS, "device": device, "monotone_constraints": "(" + ",".join(map(str, cons)) + ")"}
    dtr = xgb.QuantileDMatrix(X_tr, label=np.asarray(y_tr, np.float32), weight=_weights(w_tr),
                              enable_categorical=True)
    dva = xgb.QuantileDMatrix(X_va, label=np.asarray(y_va, np.float32), weight=_weights(w_va),
                              enable_categorical=True, ref=dtr)
    booster = xgb.train(params, dtr, num_boost_round=rounds, evals=[(dva, "val")],
                        early_stopping_rounds=early_stopping, verbose_eval=log_every)
    return XGBRecallModel(booster)
