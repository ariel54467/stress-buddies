"""M2 + M3: train every forgetting model on Duolingo and compare them in one table.

    uv run python scripts/train_forgetting.py           # full run (~3 min with a GPU; HLR is the slow part on CPU)
    uv run python scripts/train_forgetting.py --quick   # 1M training rows, smoke test, saves nothing

Writes
    reports/results/forgetting_results.{csv,md}       one results table (test split = last 10% of time)
    reports/results/forgetting_scheduler*.csv          review intervals + a sanity check
    reports/results/forgetting_*                       feature importance, word weights, predictions
    models/forgetting_lgbm_portable.txt + .json        the model the API serves
    models/hlr_portable.json                           API fallback (3 weights)
    models/forgetting_best_full.joblib                 best model overall (uses Duolingo-only features)
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch

from stressbuddies.data.duolingo import OUT_DIR as DUO_DIR
from stressbuddies.data.duolingo import load_split
from stressbuddies.events import RECENT_FEATURES
from stressbuddies.forgetting.baselines import ForgettingCurve, Leitner, MeanBaseline, Pimsleur
from stressbuddies.forgetting.features import (
    FULL_FEATURES,
    MONOTONE,
    PORTABLE_FEATURES,
    PORTABLE_FEATURES_V1,
    PRIOR_STRENGTH,
    global_accuracy,
    make_features,
)
from stressbuddies.forgetting.gbm import train_lightgbm, train_xgboost
from stressbuddies.forgetting.hlr import HalfLifeRegression, resolve_backend
from stressbuddies.forgetting.nn import NeuralRecallModel
from stressbuddies.forgetting.predictor import HLR_FILE, LGBM_FILE, LGBM_META
from stressbuddies.forgetting.scheduler import GRID_DAYS, days_until_threshold
from stressbuddies.metrics import recall_metrics
from stressbuddies.paths import MODELS, RESULTS

COLUMNS = ["timestamp", "user", "lexeme", "lang", "pos", "p_recall", "delta_days", "history_seen",
           "history_correct", "history_wrong", "session_seen", "session_correct", "user_prior_n",
           "user_prior_c", "item_prior_n", "item_prior_c", *RECENT_FEATURES, "user_in_train"]
HLR_GRID = [(0.01, 0.1), (0.01, 1e-3), (0.0, 1e-4)]  # (alpha, l2); paper default first


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def evaluate(name, features, test, p_test, val, p_val, seconds, results, preds):
    m = recall_metrics(test, p_test)
    new = ~test["user_in_train"].to_numpy()
    m_new = recall_metrics(test[new], p_test[new])
    row = {"model": name, "features": features,
           "test_log_loss": m["log_loss"], "test_AUC": m["AUC"], "test_MAE": m["MAE"],
           "test_log_loss_new_users": m_new["log_loss"], "test_AUC_new_users": m_new["AUC"],
           **{f"val_{k}": v for k, v in recall_metrics(val, p_val).items()},
           "train_seconds": round(seconds, 1)}
    results.append(row)
    preds[name if features == "-" else f"{name} | {features}"] = np.asarray(p_test, np.float32)
    log(f"{name:<42s} test log-loss {m['log_loss']:.4f}  AUC {m['AUC']:.4f}  MAE {m['MAE']:.4f}")


def markdown_table(df: pd.DataFrame) -> str:
    cols = ["model", "features", "test_log_loss", "test_AUC", "test_MAE", "test_AUC_new_users",
            "train_seconds"]
    head = ["Model", "Features", "Log-loss (lower=better)", "AUC (higher=better)", "MAE",
            "AUC, new users", "Train time (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    best_ll = df["test_log_loss"].min()
    for _, r in df[cols].iterrows():
        cells = [r["model"], r["features"]]
        for c in cols[2:6]:
            s = f"{r[c]:.4f}"
            cells.append(f"**{s}**" if c == "test_log_loss" and r[c] == best_ll else s)
        cells.append(f"{r['train_seconds']:.0f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1M training rows, save nothing")
    args = ap.parse_args()
    save = not args.quick
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    run_start = time.time()

    log(f"loading data (HLR backend: {resolve_backend('auto')})")
    train, val, test = (load_split(s, COLUMNS) for s in ("train", "val", "test"))
    if args.quick:
        train = train.sample(1_000_000, random_state=0).sort_values("timestamp", ignore_index=True)
        val = val.sample(200_000, random_state=0).reset_index(drop=True)
        test = test.sample(200_000, random_state=0).reset_index(drop=True)
    log(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")
    prior = global_accuracy(train)
    results: list[dict] = []
    preds: dict[str, np.ndarray] = {}

    # ---------------- M2: baselines ----------------
    curve = ForgettingCurve()
    for model in (MeanBaseline(), curve, Leitner(), Pimsleur()):
        t0 = time.time()
        model.fit(train)
        evaluate(model.name, "-", test, model.predict(test), val, model.predict(val),
                 time.time() - t0, results, preds)
    curve_info = {"a": curve.a_, "half_life_days": curve.half_life_, "mean_recall": float(train["p_recall"].mean())}

    # ---------------- M2: half-life regression (ours, NumPy) ----------------
    best = None
    for alpha, l2 in HLR_GRID:
        t0 = time.time()
        hlr = HalfLifeRegression(alpha=alpha, l2=l2).fit(train)
        secs = time.time() - t0
        val_ll = recall_metrics(val, hlr.predict(val))["log_loss"]
        log(f"HLR alpha={alpha} l2={l2}: val log-loss {val_ll:.4f} ({secs:.0f}s, {hlr.fit_info_})")
        if best is None or val_ll < best[0]:
            best = (val_ll, hlr, secs)
    _, hlr, secs = best
    evaluate(f"HLR (ours, alpha={hlr.alpha}, l2={hlr.l2})", "counts + word id", test, hlr.predict(test),
             val, hlr.predict(val), secs, results, preds)
    t0 = time.time()
    hlr_lex = HalfLifeRegression(alpha=hlr.alpha, l2=hlr.l2, use_lexemes=False).fit(train)
    evaluate("HLR -lex (3 weights)", "counts", test, hlr_lex.predict(test), val, hlr_lex.predict(val),
             time.time() - t0, results, preds)
    log(f"paper-loss HLR -lex weights: {hlr_lex.dense_weights()}")

    # same HLR formula, cross-entropy objective (see hlr.py for why)
    t0 = time.time()
    hlr_ll = HalfLifeRegression(objective="logloss", l2=1e-4).fit(train)
    evaluate("HLR, log-loss objective (ours)", "counts + word id", test, hlr_ll.predict(test), val,
             hlr_ll.predict(val), time.time() - t0, results, preds)
    t0 = time.time()
    hlr_ll_lex = HalfLifeRegression(objective="logloss", l2=1e-4, use_lexemes=False).fit(train)
    evaluate("HLR -lex, log-loss objective", "counts", test, hlr_ll_lex.predict(test), val,
             hlr_ll_lex.predict(val), time.time() - t0, results, preds)
    log(f"log-loss HLR -lex weights (API fallback): {hlr_ll_lex.dense_weights()}")
    if save:
        hlr.save(MODELS / "hlr_full")
        hlr_ll_lex.save(MODELS / HLR_FILE)  # 3 sensible weights -> API fallback
        vocab = pd.read_parquet(DUO_DIR / "lexeme_vocab.parquet")
        ww = hlr.word_weights().rename("weight").reset_index().rename(columns={"index": "lexeme"})
        ww.merge(vocab, on="lexeme").sort_values("weight").to_csv(
            RESULTS / "forgetting_hlr_word_weights.csv", index=False)

    # ---------------- M3: LightGBM on portable features (served by the API) ----------------
    y_tr, y_va = train["p_recall"].to_numpy(), val["p_recall"].to_numpy()
    # weights = answers per row, so training minimises the reported per-answer log-loss
    w_tr, w_va = train["session_seen"].to_numpy(), val["session_seen"].to_numpy()

    # the Phase 1 version (8 features, unweighted), kept as the "before" row
    Xtr, Xva, Xte = (make_features(d, prior, PORTABLE_FEATURES_V1) for d in (train, val, test))
    t0 = time.time()
    lgb_v1 = train_lightgbm(Xtr, y_tr, Xva, y_va)
    evaluate("LightGBM (Phase 1 version, unweighted)", "portable v1 (8)", test, lgb_v1.predict(Xte), val,
             lgb_v1.predict(Xva), time.time() - t0, results, preds)
    del Xtr, lgb_v1

    Xtr, Xva, Xte = (make_features(d, prior, PORTABLE_FEATURES) for d in (train, val, test))
    t0 = time.time()
    lgb_port = train_lightgbm(Xtr, y_tr, Xva, y_va, w_tr=w_tr, w_va=w_va)
    evaluate("LightGBM", "portable (+ recent form)", test, lgb_port.predict(Xte), val, lgb_port.predict(Xva),
             time.time() - t0, results, preds)
    importance = pd.DataFrame({"feature": PORTABLE_FEATURES,
                               "gain": lgb_port.feature_importance("gain")}).sort_values("gain", ascending=False)
    del Xtr

    # ---------------- M3: LightGBM, XGBoost and an MLP on all features ----------------
    Ftr, Fva, Fte = (make_features(d, prior, FULL_FEATURES) for d in (train, val, test))
    t0 = time.time()
    lgb_full = train_lightgbm(Ftr, y_tr, Fva, y_va, w_tr=w_tr, w_va=w_va)
    evaluate("LightGBM", "full (+language, part of speech)", test, lgb_full.predict(Fte), val,
             lgb_full.predict(Fva), time.time() - t0, results, preds)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    try:
        xgb_full = train_xgboost(Ftr, y_tr, Fva, y_va, device=device, w_tr=w_tr, w_va=w_va)
    except Exception as exc:  # e.g. an XGBoost build without CUDA
        log(f"XGBoost on {device} failed ({exc}); retrying on CPU")
        device = "cpu"
        xgb_full = train_xgboost(Ftr, y_tr, Fva, y_va, device="cpu", w_tr=w_tr, w_va=w_va)
    evaluate(f"XGBoost ({device})", "full (+language, part of speech)", test, xgb_full.predict(Fte), val,
             xgb_full.predict(Fva), time.time() - t0, results, preds)

    t0 = time.time()
    mlp = NeuralRecallModel().fit(Ftr, y_tr, Fva, y_va, w_tr=w_tr, w_va=w_va)
    evaluate(f"Small neural net ({mlp.device})", "full (+language, part of speech)", test,
             mlp.predict(Fte), val, mlp.predict(Fva), time.time() - t0, results, preds)
    del Ftr

    # ---------------- results table ----------------
    table = pd.DataFrame(results)
    suffix = "_quick" if args.quick else ""
    table.to_csv(RESULTS / f"forgetting_results{suffix}.csv", index=False)
    (RESULTS / f"forgetting_results{suffix}.md").write_text(markdown_table(table) + "\n")
    print("\n" + markdown_table(table) + "\n")

    # ---------------- scheduler: next review = when predicted recall < 90% ----------------
    def lgb_predict(state: pd.DataFrame) -> np.ndarray:
        return lgb_port.predict(make_features(state, prior, PORTABLE_FEATURES))

    sample = test.sample(min(20_000, len(test)), random_state=1).reset_index(drop=True)
    interval = days_until_threshold(lgb_predict, sample)
    sample["interval_days"] = interval
    sample["was_overdue"] = sample["delta_days"] > sample["interval_days"]
    sample["predicted"] = lgb_predict(sample)
    check = (sample.groupby("was_overdue")
             .agg(rows=("p_recall", "size"), actual_recall=("p_recall", "mean"),
                  predicted_recall=("predicted", "mean"))
             .reset_index())
    # monotonicity check on the grid: recall must never rise with time since last review
    curves = lgb_predict(sample.iloc[np.repeat(np.arange(500), len(GRID_DAYS))]
                         .reset_index(drop=True).assign(delta_days=np.tile(GRID_DAYS, 500)))
    monotone = bool(np.all(np.diff(curves.reshape(500, -1), axis=1) <= 1e-9))
    profiles = pd.DataFrame(
        [(s, c) for s, c in [(1, 1), (1, 0), (2, 2), (3, 2), (5, 5), (5, 3), (10, 10), (10, 6), (25, 24)]],
        columns=["history_seen", "history_correct"])
    profiles["history_wrong"] = profiles["history_seen"] - profiles["history_correct"]
    profiles = profiles.assign(delta_days=1.0, user_prior_n=500, user_prior_c=int(500 * prior),
                               item_prior_n=1000, item_prior_c=int(1000 * prior),
                               user_n_last20=20, user_c_last20=int(20 * prior), user_n_last100=100,
                               user_c_last100=int(100 * prior))
    profiles["recall_right_after_review"] = lgb_predict(profiles.assign(delta_days=GRID_DAYS[0]))
    profiles["lgbm_days_until_90pct"] = days_until_threshold(lgb_predict, profiles)
    profiles["lgbm_days_relative_90pct"] = days_until_threshold(lgb_predict, profiles, relative=True)
    profiles["hlr_lex_days_until_90pct"] = -hlr_ll_lex.predict_half_life(profiles) * np.log2(0.9)
    log(f"scheduler: recall curves monotone = {monotone}")
    print(check.to_string(index=False))
    print(profiles[["history_seen", "history_correct", "recall_right_after_review",
                    "lgbm_days_until_90pct", "lgbm_days_relative_90pct",
                    "hlr_lex_days_until_90pct"]].round(3).to_string(index=False))

    log(f"total run time {(time.time() - run_start) / 60:.1f} min")
    if not save:
        return
    check.to_csv(RESULTS / "forgetting_scheduler_check.csv", index=False)
    profiles.to_csv(RESULTS / "forgetting_scheduler_profiles.csv", index=False)
    importance.to_csv(RESULTS / "forgetting_lgbm_importance.csv", index=False)
    keep = test.sample(min(300_000, len(test)), random_state=2).index
    pd.DataFrame({"p_recall": test.loc[keep, "p_recall"], "session_seen": test.loc[keep, "session_seen"],
                  "delta_days": test.loc[keep, "delta_days"], "history_seen": test.loc[keep, "history_seen"],
                  **{k: v[keep] for k, v in preds.items()}}).to_parquet(
        RESULTS / "forgetting_test_predictions_sample.parquet", index=False)

    # ---------------- save models ----------------
    lgb_port.save_model(str(MODELS / LGBM_FILE))
    port_row = table[(table["model"] == "LightGBM") & table["features"].str.startswith("portable (")].iloc[0]
    meta = {
        "model": "LightGBM, portable features + recent form, trained per answer (session_seen weights)",
        "features": PORTABLE_FEATURES,
        "prior_mean": prior,
        "prior_strength": PRIOR_STRENGTH,
        "monotone_rules": {f: MONOTONE[f] for f in PORTABLE_FEATURES if f in MONOTONE},
        "trained_on": "Duolingo HLR (Settles & Meeder 2016), first 80% of time",
        "train_rows": len(train),
        "best_iteration": lgb_port.best_iteration,
        "test_metrics": {k: float(port_row[k]) for k in ("test_log_loss", "test_AUC", "test_MAE")},
        "scheduler_threshold": 0.9,
        "global_forgetting_curve": curve_info,
    }
    (MODELS / LGBM_META).write_text(json.dumps(meta, indent=2))

    full_models = {"LightGBM": lgb_full, f"XGBoost ({device})": xgb_full}
    full_rows = table[table["features"].str.startswith("full") & table["model"].isin(full_models)]
    best_name = full_rows.sort_values("test_log_loss").iloc[0]["model"]
    joblib.dump({"name": best_name, "model": full_models[best_name], "features": FULL_FEATURES,
                 "prior_mean": prior}, MODELS / "forgetting_best_full.joblib")
    log(f"saved models; best full-feature tree model = {best_name}")


if __name__ == "__main__":
    main()
