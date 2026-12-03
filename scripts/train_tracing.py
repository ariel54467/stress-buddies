"""M4: knowledge tracing on ASSISTments 2009 - baselines, BKT (ours), DKT - one results table.

    uv run python scripts/train_tracing.py            # strict + expanded data (~5 min with a GPU)
    uv run python scripts/train_tracing.py --quick    # 600 students, smoke test, saves nothing

Every model is scored on the same rows: all answers of TEST students (never seen in training)
except each student's very first answer. Classic models are fitted on train+val students; DKT
trains on train students and uses val students for early stopping.

Writes
    reports/results/tracing_results.{csv,md}
    reports/results/tracing_bkt_params.csv, tracing_example_student.csv, tracing_weak_spots_example.csv
    models/bkt_params.json     (served by the API: per-concept + default parameters)
    models/dkt_assist09.pt     (+ .json with the training curve)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from stressbuddies.data.assistments import OUT_DIR as ASSIST_DIR
from stressbuddies.data.assistments import load_events
from stressbuddies.metrics import binary_metrics
from stressbuddies.paths import MODELS, RESULTS
from stressbuddies.tracing.bkt import BKT, tune_personal_prior
from stressbuddies.tracing.dkt import DKT
from stressbuddies.tracing.pfa import PFA, ConceptAverage
from stressbuddies.tracing.weak_spots import weak_spots

# Phase 1 upgrade: bigger LSTM + how long each past answer took (picked on validation AUC over 3 seeds)
DKT_UPGRADED = {"emb_dim": 128, "hidden": 256, "dropout": 0.3, "use_response_time": True}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def markdown_table(df: pd.DataFrame) -> str:
    head = ["Data", "Model", "AUC (higher=better)", "Accuracy", "RMSE", "Log-loss", "Train time (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for data, part in df.groupby("data", sort=False):
        best = part["AUC"].max()
        for _, r in part.iterrows():
            auc = f"{r['AUC']:.4f}"
            lines.append("| " + " | ".join([
                data, r["model"], f"**{auc}**" if r["AUC"] == best else auc, f"{r['ACC']:.4f}",
                f"{r['RMSE']:.4f}", f"{r['log_loss']:.4f}", f"{r['train_seconds']:.0f}"]) + " |")
    return "\n".join(lines)


def run(mode: str, quick: bool, results: list[dict], save: bool) -> None:
    ev = load_events(mode)
    if quick:
        users = ev["user_id"].drop_duplicates().sample(600, random_state=0)
        ev = ev[ev["user_id"].isin(users)]
    train, val, test = (ev[ev["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    fit_on = pd.concat([train, val], ignore_index=True)
    label = "strict (1 row per answer)" if mode == "strict" else "expanded (multi-skill rows duplicated)"
    log(f"{label}: train {len(train):,} / val {len(val):,} / test {len(test):,} answers")

    concepts = sorted(ev["concept_id"].unique())
    preds, secs = {}, {}
    t0 = time.time()
    dkt_v1 = DKT().fit(train, val, concepts=concepts)
    secs["DKT (LSTM, Phase 1 config)"] = time.time() - t0
    preds["DKT (LSTM, Phase 1 config)"], scored = dkt_v1.predict(test)  # all but each student's 1st answer
    t0 = time.time()
    dkt = DKT(**DKT_UPGRADED).fit(train, val, concepts=concepts)
    dkt.name = "DKT (bigger LSTM + response time)"
    secs[dkt.name] = time.time() - t0
    p_dkt, _ = dkt.predict(test)
    preds[dkt.name] = p_dkt
    y = test["correct"].to_numpy()[scored]

    bkt = BKT()
    bkt_classic = BKT(max_slip=0.1)  # Corbett & Anderson's classic bound
    bkt_classic.name = "BKT, classic bounds (slip <= 0.1)"
    for model in (ConceptAverage(), PFA(), bkt, bkt_classic):
        t0 = time.time()
        model.fit(fit_on)
        secs[model.name] = time.time() - t0
        preds[model.name] = model.predict(test)

    # The app's real situation: no fitted parameters for ANY concept (EECS concepts are all new).
    # Classmates = students outside the test set; the personal start is tuned on validation students.
    t0 = time.time()
    bkt.personal, val_auc = tune_personal_prior(bkt, val, classmates=train)
    log(f"  personal start picked on val: b_user={bkt.personal.b_user} b_item={bkt.personal.b_item} "
        f"cap={bkt.personal.cap} (val AUC {val_auc:.4f})")
    new_same = "BKT, every concept new: same start for everyone"
    new_personal = "BKT, every concept new: personal start (served)"
    preds[new_same] = bkt.predict_as_new_concepts(test, classmates=fit_on)
    preds[new_personal] = bkt.predict_as_new_concepts(test, classmates=fit_on, personal=bkt.personal)
    secs[new_same], secs[new_personal] = 0.0, time.time() - t0
    for name, p in preds.items():
        m = binary_metrics(y, p[scored])
        results.append({"data": label, "model": name, **m, "train_seconds": round(secs[name], 1),
                        "scored_answers": int(scored.sum())})
        log(f"  {name:<28s} AUC {m['AUC']:.4f}  ACC {m['ACC']:.4f}  RMSE {m['RMSE']:.4f}")

    if not (save and mode == "strict"):
        return
    # Concepts we have no data on (every EECS concept, for now) use bkt.default: all concepts pooled
    # with the CONSERVATIVE slip <= 0.1 bound (looser bounds called a 7/14 student "mastered"),
    # started from the personal prior.
    bkt.save(MODELS / "bkt_params.json")
    dkt.save(MODELS / "dkt_assist09.pt")
    names = pd.read_parquet(ASSIST_DIR / mode / "concepts.parquet").set_index("concept_id")["name"]
    params = pd.DataFrame([{"concept_id": c, "name": names.get(c, "?"), "students": bkt.n_students_.get(c, 0),
                            **vars(p)} for c, p in bkt.params.items()])
    params.sort_values("students", ascending=False).to_csv(RESULTS / "tracing_bkt_params.csv", index=False)

    # one test student, one concept: how BKT and DKT update after each answer
    stats = test.groupby(["user_id", "concept_id"])["correct"].agg(["size", "mean"])
    pick = stats[stats["size"].between(15, 40) & stats["mean"].between(0.3, 0.8)]  # long and mixed
    (uid, cid) = pick.sort_values("size", ascending=False).index[0]
    mask = ((test["user_id"] == uid) & (test["concept_id"] == cid)).to_numpy()
    rows = test[mask].sort_values("timestamp")
    _, traj = bkt.mastery(rows["correct"].tolist(), cid)
    pd.DataFrame({"step": np.arange(1, len(rows) + 1), "correct": rows["correct"].to_numpy(),
                  "bkt_p_correct": preds[bkt.name][rows.index], "bkt_mastery_after": traj[1:],
                  "dkt_p_correct": p_dkt[rows.index], "concept": names.get(cid, cid)}).to_csv(
        RESULTS / "tracing_example_student.csv", index=False)

    # weak spots for that student, with illustrative exam weights (% of the exam per concept)
    hist = test[test["user_id"] == uid]
    mastery = {c: bkt.mastery(g.sort_values("timestamp")["correct"].tolist(), c)[0]
               for c, g in hist.groupby("concept_id")}
    rng = np.random.default_rng(0)
    weights = dict(zip(mastery, np.round(rng.dirichlet(np.ones(len(mastery))) * 100, 1), strict=True))
    ws = weak_spots(mastery, weights, top_k=None)
    ws["name"] = ws["concept_id"].map(names)
    ws.to_csv(RESULTS / "tracing_weak_spots_example.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for mode in ("strict", "expanded"):
        run(mode, args.quick, results, save=not args.quick)
    table = pd.DataFrame(results)
    suffix = "_quick" if args.quick else ""
    table.to_csv(RESULTS / f"tracing_results{suffix}.csv", index=False)
    (RESULTS / f"tracing_results{suffix}.md").write_text(markdown_table(table) + "\n")
    print("\n" + markdown_table(table))


if __name__ == "__main__":
    main()
