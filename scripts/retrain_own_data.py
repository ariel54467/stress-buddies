"""Phase 4: retrain on Stress Buddies' own answers and compare with the public-data models.

    # the real beta (export first: scripts/beta_admin.py export --out data/beta)
    uv run python scripts/retrain_own_data.py --events data/beta/answer_events.csv
    uv run python scripts/retrain_own_data.py --events data/beta/answer_events.csv --serve   # if it wins

    # dry run on SIMULATED students (stressbuddies/simulation.py), before the beta has data
    uv run python scripts/retrain_own_data.py --simulate

Writes reports/results/retrain_<tag>.md + .csv and reports/figures/p4b_<tag>_forgetting.png.
--serve saves the own-data model as models/forgetting_lgbm_own.* (the API then serves it) only if it beats
the public model on BOTH the validation and the test window and there are >= 2000 review answers. Never with
--simulate: a model of made-up students must not reach real ones.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stressbuddies import retrain  # noqa: E402
from stressbuddies.forgetting.predictor import LGBMRecallModel  # noqa: E402
from stressbuddies.paths import FIGURES, MODELS, RESULTS  # noqa: E402
from stressbuddies.plotting import INK_2, SERIES, legend_above, pct_axis, use_style  # noqa: E402
from stressbuddies.simulation import SimConfig, simulate  # noqa: E402
from stressbuddies.tracing.bkt import BKT  # noqa: E402

DELAY_BINS = [0, 1, 2, 4, 7, 14, 60]


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def delay_figure(split: retrain.Split, res: retrain.ForgettingResult, path: Path, title: str) -> None:
    """What happened vs what each model expected, by days since the last review (test answers)."""
    use_style()
    test = split.test.copy()
    test["bin"] = pd.cut(test["delta_days"], DELAY_BINS, right=False)
    centers = [(a + b) / 2 for a, b in itertools.pairwise(DELAY_BINS)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    obs = test.groupby("bin", observed=False)["correct"].agg(["mean", "size"])
    keep = obs["size"].to_numpy() >= 5
    show = {"Public LightGBM (Duolingo, served now)": SERIES[0], "Own LightGBM (our answers only)": SERIES[1],
            "Public + own (fine-tuned)": SERIES[2]}
    for name, color in show.items():
        test["p"] = res.predictors[name](split.test)
        pred = test.groupby("bin", observed=False)["p"].mean().to_numpy()
        ax.plot(np.array(centers)[keep], pred[keep], color=color, marker="o", markersize=5, label=name)
    ax.scatter(np.array(centers)[keep], obs["mean"].to_numpy()[keep], s=46, color="#191919", zorder=5,
               label="what actually happened (share right)")
    ax.set_xscale("symlog", linthresh=1)
    names = ["<1", "1-2", "2-4", "4-7", "7-14", "14+"]
    ax.set_xticks(np.array(centers)[keep])  # bins with fewer than 5 answers are left out
    ax.set_xticklabels([f"{lab}\nn={n}" for lab, n in zip(np.array(names)[keep], obs["size"][keep], strict=True)],
                       color=INK_2)
    ax.set_xlabel("days since the last review of that topic")
    ax.set_ylabel("chance of a right answer")
    pct_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_title(title, pad=34)
    legend_above(ax, ncols=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--events", help="answer_events.csv from scripts/beta_admin.py export")
    src.add_argument("--simulate", action="store_true", help="simulated students (dry run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5, help="--simulate: repeat with seeds seed..seed+N-1, report mean/sd")
    ap.add_argument("--students", type=int, default=15)
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--serve", action="store_true", help="save the own model for the API if it wins")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    if args.simulate:
        events, _ = simulate(SimConfig(n_students=args.students, days=args.days, seed=args.seed))
        tag, what = args.tag or "simulated", (f"SIMULATED students ({args.students} students, {args.days} days, "
                                              f"seed {args.seed}; stressbuddies/simulation.py) - NOT real data")
    else:
        events = retrain.load_events(args.events)
        tag, what = args.tag or "own_data", f"Stress Buddies beta answers ({args.events})"
    split = retrain.time_split(events)
    n_users = events["user_id"].nunique()
    print(f"{what}\n{len(events)} answers by {n_users} users; review rows train/val/test = "
          f"{len(split.train)}/{len(split.val)}/{len(split.test)}", flush=True)
    if min(len(split.train), len(split.val), len(split.test)) < 30:
        print("not enough review answers yet (need >= 30 in each time window); keep the beta running")
        return 1

    public = LGBMRecallModel.load(MODELS)
    res = retrain.compare_forgetting(split, public)
    bkt = retrain.compare_bkt(events, BKT.load(MODELS / "bkt_params.json"), split.val_start, split.test_start)
    fig = FIGURES / f"p4b_{tag}_forgetting.png"
    delay_figure(split, res, fig, "Forgetting on the test weeks: models vs what happened"
                 + (" (simulated students)" if args.simulate else ""))

    table = res.table.sort_values("test_log_loss", ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"retrain_{tag}_forgetting.csv", index=False)
    res.schedule.to_csv(RESULTS / f"retrain_{tag}_schedule.csv", index=False)
    bkt.to_csv(RESULTS / f"retrain_{tag}_bkt.csv", index=False)

    pub = res.table.set_index("model").loc["Public LightGBM (Duolingo, served now)"]
    own_name = min(("Own LightGBM (our answers only)", "Public + own (fine-tuned)"),
                   key=lambda m: res.table.set_index("model").loc[m, "val_log_loss"])  # picked on validation
    own = res.table.set_index("model").loc[own_name]
    wins = own["val_log_loss"] < pub["val_log_loss"] and own["test_log_loss"] < pub["test_log_loss"]
    verdict = (f"**{own_name}** (picked on the validation window) vs the public model on the test window: "
               f"log-loss {own['test_log_loss']:.4f} vs {pub['test_log_loss']:.4f}, AUC {own['test_AUC']:.3f} vs "
               f"{pub['test_AUC']:.3f} -> {'the own-data model wins' if wins else 'the public model stays'}.")
    served = "no (--serve not given)"
    if args.serve:
        if args.simulate:
            served = "no: never serve a model trained on simulated students"
        elif not wins:
            served = "no: it did not beat the public model on both windows"
        elif len(split.train) + len(split.val) + len(split.test) < retrain.MIN_ROWS_TO_SERVE:
            served = f"no: fewer than {retrain.MIN_ROWS_TO_SERVE} review answers"
        else:
            booster, prior = ((res.own_booster, res.own_prior) if own_name.startswith("Own")
                              else (res.tuned_booster, res.tuned_prior))
            info = {"which": own_name, "test_log_loss_own": float(own["test_log_loss"]),
                    "test_log_loss_public": float(pub["test_log_loss"]),
                    "review_rows": int(len(split.train) + len(split.val) + len(split.test)), "users": int(n_users)}
            retrain.save_own(booster, prior, MODELS, info)
            served = f"yes: saved {own_name} as models/{retrain.OWN_FILE} (restart the API)"

    spread = ""
    if args.simulate and args.seeds > 1:  # one simulated class is noisy: repeat with other seeds
        runs = [res.table.assign(seed=args.seed)]
        for s in range(args.seed + 1, args.seed + args.seeds):
            ev_s, _ = simulate(SimConfig(n_students=args.students, days=args.days, seed=s))
            runs.append(retrain.compare_forgetting(retrain.time_split(ev_s), public).table.assign(seed=s))
        allr = pd.concat(runs)
        agg = allr.groupby("model").agg(test_log_loss_mean=("test_log_loss", "mean"),
                                        test_log_loss_sd=("test_log_loss", "std"),
                                        test_AUC_mean=("test_AUC", "mean"), test_AUC_sd=("test_AUC", "std"))
        agg = agg.sort_values("test_log_loss_mean").reset_index()
        pub_ll = allr[allr["model"].str.startswith("Public LightGBM")].set_index("seed")["test_log_loss"]
        own_ll = allr[allr["model"].str.startswith("Own LightGBM")].set_index("seed")["test_log_loss"]
        agg.to_csv(RESULTS / f"retrain_{tag}_seeds.csv", index=False)
        spread = "\n".join([f"## Over {args.seeds} simulated classes (seeds {args.seed}-{args.seed + args.seeds - 1})",
                            "", md_table(agg), "",
                            f"Own LightGBM beat the public model in {int((own_ll < pub_ll).sum())} of {args.seeds} "
                            "classes.", ""])

    md = [f"# Retraining on {('SIMULATED' if args.simulate else 'our own')} data", "", what, "",
          f"{len(events)} answers by {n_users} users. Split by time: train before {split.val_start:%Y-%m-%d %H:%M}, "
          f"validation until {split.test_start:%Y-%m-%d %H:%M}, test after (review answers: "
          f"{len(split.train)} / {len(split.val)} / {len(split.test)}).", "",
          "## Forgetting model (test = the last 20% of the time span)", "", md_table(table), "", verdict, "",
          "## Scheduling: when is each topic due again right after a test answer? (rule: recall < 90%)", "",
          md_table(res.schedule, 3), "", "## Knowledge tracing (next-answer prediction, test window)", "",
          md_table(bkt), "", spread, f"Served: {served}", "", f"Figure: `reports/figures/{fig.name}`",
          f"Run time: {time.perf_counter() - t0:.1f} s"]
    (RESULTS / f"retrain_{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
