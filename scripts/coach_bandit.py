"""Phase 4c: learn which study method works when (a contextual bandit) from the coach's logged suggestions.

    # the real beta (export first: scripts/beta_admin.py export --out data/beta; run it with COACH_EXPLORE=0.2)
    uv run python scripts/coach_bandit.py --beta data/beta
    uv run python scripts/coach_bandit.py --beta data/beta --serve     # only if it clearly beats the rules

    # dry run on SIMULATED students (stressbuddies/coach_sim.py), before the beta has data (~5 min)
    uv run python scripts/coach_bandit.py --simulate

Rewards come from the logs (stressbuddies.bandit.rewards_from_logs): a session within 2 hours of the
suggestion, at least as accurate as usual, and (opted-in students) more energy at the next check-in.
The learned policy is trained on the first 70% of the logs (by time) and compared with the rules on the last
30% by inverse propensity scoring. --serve saves it as models/coach_bandit.json (the API then uses it; set
COACH_POLICY=rules to turn it off) only if serve_gate() finds no reason against it. Never with --simulate.

Writes reports/results/bandit_<tag>.md (+ .csv) and, for --simulate, reports/figures/p4c_bandit_learning.png.
"""

from __future__ import annotations

import argparse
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

from stressbuddies import bandit  # noqa: E402
from stressbuddies.coach_sim import CoachSimConfig, oracle_policy, simulate_coach  # noqa: E402
from stressbuddies.paths import FIGURES, MODELS, RESULTS  # noqa: E402
from stressbuddies.plotting import INK_2, NEUTRAL, SERIES, pct_axis, plain_log_axis, use_style  # noqa: E402

TRAIN_SHARE = 0.7
SIZES = [("the beta: 15 students x 3 weeks", 15, 21), ("40 students x 6 weeks", 40, 42),
         ("100 students x 9 weeks", 100, 63), ("300 students x 9 weeks", 300, 63)]
EPSILONS = [0.1, 0.2, 0.3]
SEEDS = range(5)
TRUTH_STUDENTS = 200  # fresh simulated students per "true value" run (common random numbers)


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def time_split(logs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    cut = logs["timestamp"].quantile(TRAIN_SHARE)
    return logs["timestamp"] <= cut, logs["timestamp"] > cut


def learn_and_compare(logs: pd.DataFrame, rewards: pd.Series, n_boot: int = 1000) -> tuple[bandit.LinUCB, dict]:
    train, test = time_split(logs)
    model = bandit.fit_bandit(logs[train], rewards[train])
    res = bandit.compare_policies(logs[test].reset_index(drop=True), rewards[test].reset_index(drop=True), model,
                                  n_boot=n_boot)
    return model, res


# ------------------------------------------------------------------------------------------- simulated
def true_value(seed: int, policy=None, epsilon: float = 0.0, truth: str = "differs") -> float:
    """Average reward when `policy` really runs on fresh simulated students (the ground truth)."""
    logs, events = simulate_coach(CoachSimConfig(n_students=TRUTH_STUDENTS, days=21, seed=1000 + seed,
                                                 epsilon=epsilon, truth=truth), policy)
    return float(bandit.rewards_from_logs(logs, events).mean())


def learned(model: bandit.LinUCB):
    return lambda ctx, rule_method: model.choose(bandit.context_vector(ctx), rule_method, **bandit.SWITCH)


def estimator_check() -> pd.DataFrame:
    """Does IPS on logged data recover the true value of policies that were never run?"""
    rows = []
    for seed in SEEDS:
        logs, events = simulate_coach(CoachSimConfig(n_students=300, days=21, seed=seed, epsilon=0.2))
        r = bandit.rewards_from_logs(logs, events).to_numpy()
        oracle = oracle_policy("differs")
        ctxs = logs.to_dict("records")
        policies = {"the rules": None, "always flashcards": "flashcards", "always mock exam": "mock_exam",
                    "always feynman": "feynman", "best possible (knows the true mood)": oracle}
        for name, pol in policies.items():
            if pol is None:
                acts, truth = logs["rule_method"].to_numpy(), true_value(seed)
            elif isinstance(pol, str):
                acts = np.full(len(logs), pol, object)
                truth = true_value(seed, lambda c, rm, m=pol: m)
            else:
                acts = np.array([pol(c, c["rule_method"]) for c in ctxs], object)
                truth = true_value(seed, pol)
            rows.append({"seed": seed, "policy": name, "estimated": bandit.snips(acts, logs, r), "true": truth,
                         "agree": int((acts == logs["method"].to_numpy()).sum())})
    return pd.DataFrame(rows)


def learning_runs(truth: str, epsilons: list[float]) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        rules_true = true_value(seed, truth=truth)
        for label, n, days in SIZES:
            for eps in epsilons:
                t0 = time.time()
                logs, events = simulate_coach(CoachSimConfig(n_students=n, days=days, seed=seed, epsilon=eps,
                                                             truth=truth))
                rewards = bandit.rewards_from_logs(logs, events)
                model, res = learn_and_compare(logs, rewards, n_boot=500)
                n_explored = int((logs["method"] != logs["rule_method"]).sum())
                no = bandit.serve_gate(len(logs), n_explored, res, simulated=False)  # as if it were real data
                gain_true = true_value(seed, learned(model), truth=truth) - rules_true
                rows.append({"truth": truth, "seed": seed, "size": label, "students": n, "days": days,
                             "epsilon": eps, "logged": len(logs), "explored": n_explored,
                             "est_gain": res["gain"], "gain_low": res["gain_low"], "gain_high": res["gain_high"],
                             "changed": res["share_changed"], "true_gain": gain_true, "gate_pass": not no,
                             "rules_true": rules_true})
                print(f"  {truth:7} seed {seed} {label:32} eps {eps:.1f}: {len(logs):6d} logged, true gain "
                      f"{gain_true:+.4f}, est {res['gain']:+.3f} [{res['gain_low']:+.3f}, {res['gain_high']:+.3f}]"
                      f"{'  SERVE' if not no else ''} ({time.time() - t0:.1f} s)", flush=True)
    return pd.DataFrame(rows)


def figure(runs: pd.DataFrame, ceiling: float, path: Path) -> None:
    use_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True)
    agg = (runs.groupby(["epsilon", "size"], as_index=False)
           .agg(logged=("logged", "mean"), gain=("true_gain", "mean"), serve=("gate_pass", "mean"))
           .sort_values("logged"))
    for i, eps in enumerate(EPSILONS):
        d = agg[agg["epsilon"] == eps]
        style = {"marker": "osD"[i], "ms": 5, "lw": 2, "color": SERIES[i], "label": f"explore {eps:.0%}"}
        a1.plot(d["logged"], d["gain"], **style)
        a2.plot(d["logged"], d["serve"], **style)
    a1.axhline(0, color=NEUTRAL, lw=1)
    a1.axhline(ceiling, color=INK_2, lw=1, ls="--")
    a1.text(agg["logged"].min(), ceiling, "best possible (knows the true mood)", va="bottom", fontsize=8, color=INK_2)
    a1.text(agg["logged"].min(), 0, "= the rules", va="bottom", fontsize=8, color=INK_2)
    a1.set_title("True gain of the learned policy over the rules")
    a1.set_ylabel("reward per suggestion (mean of 5 classes)")
    a2.set_title("Share of classes where the gate serves it")
    a2.set_ylim(-0.03, 1.03)
    pct_axis(a2)
    for ax in (a1, a2):
        ax.set_xscale("log")
        plain_log_axis(ax)
        ax.set_xlabel("suggestions logged (simulated)")
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_simulated() -> None:
    t0 = time.time()
    print("1/3 does IPS recover the true value of policies that never ran?", flush=True)
    est = estimator_check()
    print("2/3 learning curve (truth: the rules are NOT the best)", flush=True)
    runs = learning_runs("differs", EPSILONS)
    print("3/3 false-alarm check (truth: the rules ARE the best)", flush=True)
    alarms = learning_runs("rules", [0.2])
    oracle_gain = np.mean([true_value(s, oracle_policy("differs")) - true_value(s) for s in SEEDS])
    explore_cost = pd.DataFrame([{"epsilon": e,
                                  "cost": np.mean([true_value(s) - true_value(s, None, e) for s in SEEDS])}
                                 for e in EPSILONS])

    RESULTS.mkdir(parents=True, exist_ok=True)
    est.to_csv(RESULTS / "bandit_simulated_estimator.csv", index=False)
    all_runs = pd.concat([runs, alarms], ignore_index=True)
    all_runs.to_csv(RESULTS / "bandit_simulated_runs.csv", index=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure(runs, oracle_gain, FIGURES / "p4c_bandit_learning.png")

    e = (est.assign(err=(est["estimated"] - est["true"]).abs())
         .groupby("policy", sort=False)
         .agg(estimated=("estimated", "mean"), true=("true", "mean"), mean_abs_error=("err", "mean"),
              agreeing_logs=("agree", "mean")).reset_index())
    e["agreeing_logs"] = e["agreeing_logs"].round().astype(int)
    curve = runs.groupby(["size", "epsilon"], sort=False).agg(
        logged=("logged", "mean"), explored=("explored", "mean"), changed=("changed", "mean"),
        true_gain=("true_gain", "mean"), true_gain_sd=("true_gain", "std"), est_gain=("est_gain", "mean"),
        served=("gate_pass", "sum")).reset_index()
    curve["logged"] = curve["logged"].round().astype(int)
    curve["explored"] = curve["explored"].round().astype(int)
    curve["served"] = curve["served"].astype(int).astype(str) + " / 5"
    fa = alarms.groupby("size", sort=False).agg(logged=("logged", "mean"), true_gain=("true_gain", "mean"),
                                                served=("gate_pass", "sum")).reset_index()
    fa["logged"] = fa["logged"].round().astype(int)
    fa["served"] = fa["served"].astype(int).astype(str) + " / 5"
    served = runs[runs["gate_pass"]]
    md = ["# Bandit coach: dry run on SIMULATED students (stressbuddies/coach_sim.py)", "",
          f"Made-up truth, 5 simulated classes per setting, {TRUTH_STUDENTS} fresh students per true value. "
          f"Rules' true reward per suggestion: {runs['rules_true'].mean():.3f}; best possible: "
          f"{runs['rules_true'].mean() + oracle_gain:.3f} (+{oracle_gain:.3f}).", "",
          "## 1. IPS estimate vs true value (300 students x 3 weeks, 20% exploration)", "", md_table(e), "",
          "## 2. Learned policy vs the rules (truth: the rules are not the best)", "", md_table(curve), "",
          f"Served runs: {len(served)}; their true gain: "
          + (f"{served['true_gain'].mean():+.4f} (min {served['true_gain'].min():+.4f})" if len(served) else "-"), "",
          "## 3. False alarms (truth: the rules are the best, 20% exploration)", "", md_table(fa), "",
          "## Cost of exploring (true reward lost per suggestion while exploring)", "", md_table(explore_cost, 4), "",
          f"_{time.time() - t0:.0f} s_"]
    (RESULTS / "bandit_simulated.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


# ------------------------------------------------------------------------------------------- real beta
def read_csv(path: Path, required: bool = True) -> pd.DataFrame | None:
    if not path.exists():
        if required:
            raise SystemExit(f"missing {path}: export the beta first (scripts/beta_admin.py export --out ...)")
        return None
    df = pd.read_csv(path)
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    return df


def run_beta(folder: Path, serve: bool) -> int:
    logs = read_csv(folder / "coach_log.csv").sort_values("timestamp", kind="stable").reset_index(drop=True)
    events = read_csv(folder / "answer_events.csv")
    checkins = read_csv(folder / "checkins.csv", required=False)
    if logs.empty:
        raise SystemExit("coach_log.csv is empty: no study suggestion was logged")
    rewards = bandit.rewards_from_logs(logs, events, checkins)
    model, res = learn_and_compare(logs, rewards)
    n_explored = int((logs["method"] != logs["rule_method"]).sum())
    no = bandit.serve_gate(len(logs), n_explored, res, simulated=False)
    values = bandit.method_values(logs, rewards)
    RESULTS.mkdir(parents=True, exist_ok=True)
    values.to_csv(RESULTS / "bandit_beta_methods.csv", index=False)
    md = ["# Bandit coach on the beta's logs", "",
          f"{len(logs)} study suggestions from {logs['user_id'].nunique()} students, {n_explored} explored; mean "
          f"reward {rewards.mean():.3f} (sessions within 2 h: {(rewards > 0).mean():.0%}).", "",
          "## Per method", "", md_table(values), "",
          f"## Learned policy vs the rules (trained on the first {TRAIN_SHARE:.0%}, scored on the rest)", "",
          md_table(pd.DataFrame([res])), "",
          "**Serve?** " + ("yes" if not no else "no: " + "; ".join(no))]
    (RESULTS / "bandit_beta.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    if serve:
        if no:
            print("\nnot served (see above). The coach keeps the rules.")
            return 1
        policy = bandit.CoachPolicy(model=model, info={"trained_on": int(time_split(logs)[0].sum()),
                                                       "gain": res["gain"], "gain_low": res["gain_low"],
                                                       "made": pd.Timestamp.now(tz="UTC").isoformat()})
        policy.save(MODELS / bandit.MODEL_FILE)
        print(f"\nserved: {MODELS / bandit.MODEL_FILE} (restart the API; COACH_POLICY=rules turns it off)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--simulate", action="store_true", help="dry run on simulated students")
    g.add_argument("--beta", type=Path, help="folder with coach_log.csv, answer_events.csv (+ checkins.csv)")
    ap.add_argument("--serve", action="store_true", help="save the learned policy for the API if the gate allows")
    args = ap.parse_args(argv)
    if args.simulate:
        if args.serve:
            raise SystemExit("--serve is refused with --simulate: a policy learned on made-up students never "
                             "reaches real ones")
        run_simulated()
        return 0
    return run_beta(args.beta, args.serve)


if __name__ == "__main__":
    sys.exit(main())
