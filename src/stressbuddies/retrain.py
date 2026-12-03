"""Phase 4: retrain the models on Stress Buddies' OWN answer log and compare with the public-data versions.

The plan: *"after 2-3 weeks of real logs, retrain the forgetting model on your own data and compare with
the public-dataset version"*. Same rules as Phase 1:
  * split by TIME: train on the first 65% of the time span, pick settings on the next 15%, report on the
    last 20% (the answers the app would have had to predict). Every feature uses only the past.
  * judge by log-loss and AUC per answer (accuracy is easy to game).

Forgetting model, all on the same test answers:
  Always predict the average        baseline
  Global forgetting curve           baseline (2 numbers for everyone)
  Public LightGBM (Duolingo, served) the model the app uses today, unchanged
  Own LightGBM                      same features, trained only on our answers
  Public + own (fine-tuned)         the Duolingo trees, plus trees fitted to our answers' residuals
Plus the scheduling problem from Phase 1 ("review when recall < 90%" mostly means "now" or "not this
year" with Duolingo's flat curves): share of reviews scheduled within an hour / after a year, median.

Knowledge tracing: BKT as served (pooled defaults + personal start, since EECS concepts are "new") vs BKT
refitted per concept on our answers, scored on the same last-20% answers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from stressbuddies.events import training_rows
from stressbuddies.forgetting.baselines import ForgettingCurve, MeanBaseline
from stressbuddies.forgetting.features import PORTABLE_FEATURES, make_features, monotone_constraints
from stressbuddies.forgetting.gbm import LGB_PARAMS
from stressbuddies.forgetting.predictor import OWN_FILE, OWN_META, LGBMRecallModel
from stressbuddies.forgetting.scheduler import days_until_threshold
from stressbuddies.metrics import binary_metrics, clip_prob, log_loss
from stressbuddies.tracing.bkt import BKT

# small data (a class, not Duolingo): small trees, many leaves would memorise
SMALL_LGB = {"num_leaves": 15, "min_data_in_leaf": 20, "learning_rate": 0.05, "lambda_l2": 5.0,
             "feature_fraction": 1.0, "bagging_fraction": 0.9}
MIN_ROWS_TO_SERVE = 2000  # fewer review answers than this: report, but never replace the served model


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_start: pd.Timestamp
    test_start: pd.Timestamp


def load_events(path: str | Path) -> pd.DataFrame:
    ev = pd.read_csv(path)
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True, format="ISO8601")
    ev["correct"] = ev["correct"].astype(int)
    return ev.sort_values("timestamp", kind="stable", ignore_index=True)


def time_split(events: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.2) -> Split:
    """Review rows (answers with an earlier answer on the same concept) split by time; features from the
    whole log use only the past, so the test rows still "know" the training answers, like the app would."""
    rows = training_rows(events)
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], utc=True)
    rows["p_recall"] = rows["correct"].astype(float)  # one answer per row: the Duolingo metrics apply as is
    rows["session_seen"] = 1
    rows["session_correct"] = rows["correct"].astype(int)
    t0, t1 = events["timestamp"].min(), events["timestamp"].max()
    val_start = t0 + (t1 - t0) * (1 - val_frac - test_frac)
    test_start = t0 + (t1 - t0) * (1 - test_frac)
    t = rows["timestamp"]
    return Split(rows[t < val_start], rows[(t >= val_start) & (t < test_start)], rows[t >= test_start],
                 val_start, test_start)


@dataclass
class ForgettingResult:
    table: pd.DataFrame
    schedule: pd.DataFrame
    predictors: dict = field(repr=False)
    own_booster: lgb.Booster | None = field(default=None, repr=False)
    own_prior: float = 0.0
    tuned_booster: lgb.Booster | None = field(default=None, repr=False)
    tuned_prior: float = 0.0  # the fine-tuned model keeps the public model's feature smoothing


def _scores(df: pd.DataFrame, p: np.ndarray) -> dict:
    y = df["correct"].to_numpy(np.float64)
    m = binary_metrics(y, p) if 0 < y.mean() < 1 else {"AUC": float("nan"), "log_loss": log_loss(y, p)}
    return {"log_loss": m["log_loss"], "AUC": m["AUC"], "mean_pred": float(np.mean(p)), "mean_true": float(y.mean())}


def _train_own(split: Split, prior: float, init: lgb.Booster | None = None) -> lgb.Booster:
    params = {**LGB_PARAMS, **SMALL_LGB, "monotone_constraints": monotone_constraints(PORTABLE_FEATURES)}
    if init is not None:
        params["learning_rate"] = 0.02  # small steps away from the Duolingo trees
    xtr, xva = (make_features(d, prior, PORTABLE_FEATURES) for d in (split.train, split.val))
    dtr = lgb.Dataset(xtr, label=split.train["correct"].to_numpy(np.float32), free_raw_data=False)
    dva = lgb.Dataset(xva, label=split.val["correct"].to_numpy(np.float32), reference=dtr)
    return lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva], init_model=init,
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def schedule_stats(predict, states: pd.DataFrame, threshold: float = 0.9, relative: bool = False) -> dict:
    """When would each test answer's concept be due again right after it (delta reset to 0)? The Phase 1
    problem: with flat curves the answer is "now" (< 1 hour) or "not within a year". relative=True: "due when
    you've lost 10% of what you had right after the review" instead of "below 90%"."""
    after = states.copy()
    after["history_seen"] = after["history_seen"] + 1
    after["history_correct"] = after["history_correct"] + after["correct"]
    after["history_wrong"] = after["history_seen"] - after["history_correct"]
    days = days_until_threshold(predict, after, threshold=threshold, relative=relative)
    return {"due within 1 hour": float(np.mean(days <= 1 / 24)), "due after 1 year": float(np.mean(days >= 365)),
            "median days": float(np.median(days)), "in between": float(np.mean((days > 1 / 24) & (days < 365)))}


def compare_forgetting(split: Split, public: LGBMRecallModel) -> ForgettingResult:
    prior = float(split.train["correct"].mean())
    mean = MeanBaseline().fit(split.train)
    curve = ForgettingCurve().fit(split.train)
    own = _train_own(split, prior)
    tuned = _train_own(split, public.prior_mean, init=public.booster)  # keeps the public feature smoothing
    predictors = {
        "Always predict the average": mean.predict,
        "Global forgetting curve": curve.predict,
        "Public LightGBM (Duolingo, served now)": public.predict,
        "Own LightGBM (our answers only)": lambda d: clip_prob(own.predict(make_features(d, prior,
                                                                                         PORTABLE_FEATURES))),
        "Public + own (fine-tuned)": lambda d: clip_prob(tuned.predict(make_features(d, public.prior_mean,
                                                                                     PORTABLE_FEATURES))),
    }
    rows, sched = [], []
    for name, f in predictors.items():
        rows.append({"model": name, **{f"val_{k}": v for k, v in _scores(split.val, f(split.val)).items()
                                       if k in ("log_loss", "AUC")},
                     **{f"test_{k}": v for k, v in _scores(split.test, f(split.test)).items()}})
        if "LightGBM" in name or "fine-tuned" in name:
            for rule, rel in (("recall < 90%", False), ("lost 10% of it", True)):
                sched.append({"model": name, "rule": rule, **schedule_stats(f, split.test, relative=rel)})
    return ForgettingResult(pd.DataFrame(rows), pd.DataFrame(sched), predictors, own, prior, tuned,
                            public.prior_mean)


def compare_bkt(events: pd.DataFrame, served: BKT, val_start: pd.Timestamp, test_start: pd.Timestamp) -> pd.DataFrame:
    """Next-answer prediction on the answers after test_start, by both BKT versions."""
    ev = events.sort_values("timestamp", kind="stable", ignore_index=True)
    scored = (ev["timestamp"] >= test_start).to_numpy()
    in_train = (ev["timestamp"] < val_start).to_numpy()
    # BKT sorts by plain numbers: seconds since 1970 instead of time-zone-aware datetimes
    ev = ev.assign(timestamp=(ev["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds())
    train = ev[in_train]
    y = ev["correct"].to_numpy()[scored]
    refit = BKT().fit(train)  # per concept, on our answers before the validation window
    # as served: every student's personal start uses CLASSMATES' answers only (the API's exclude_user),
    # so each student is predicted with a classmates table that leaves them out
    as_served = np.empty(len(ev))
    for user, rows in ev.groupby("user_id").groups.items():
        mates = train[train["user_id"] != user]
        as_served[rows] = served.predict_as_new_concepts(ev.loc[rows], mates, served.personal)
    preds = {
        "BKT as served (defaults + personal start)": as_served,
        "BKT refitted per concept on our answers": refit.predict(ev),
    }
    out = []
    for name, p in preds.items():
        m = binary_metrics(y, p[scored])
        out.append({"model": name, "test_log_loss": m["log_loss"], "test_AUC": m["AUC"],
                    "test_answers": int(scored.sum())})
    return pd.DataFrame(out)


def save_own(booster: lgb.Booster, prior: float, models_dir: Path, info: dict) -> None:
    booster.save_model(str(models_dir / OWN_FILE))
    meta = {"model": "LightGBM on portable features, trained on Stress Buddies' own answers",
            "features": PORTABLE_FEATURES, "prior_mean": prior, "serve": True, **info}
    (models_dir / OWN_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
