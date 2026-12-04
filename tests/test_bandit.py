"""Phase 4c: the bandit coach - exploration with known odds, rewards from the logs, off-policy scoring, the
learned policy and the serving gate. The data here is SIMULATED (stressbuddies/coach_sim.py) or hand-made."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import coach_bandit
from stressbuddies import bandit
from stressbuddies.bandit import ARMS, CoachPolicy, LinUCB, context_vector, explore
from stressbuddies.coach_sim import CoachSimConfig, rule_pick, simulate_coach

T = pd.Timestamp("2026-12-07 12:00", tz="UTC")


def test_context_vector():
    x = context_vector({"mood": "tired", "days_until_exam": 2, "trend": "plateau", "fading_concepts": 6,
                        "local_hour": 23})
    assert x.tolist() == [1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1] and len(x) == len(bandit.FEATURES)
    # mood tracking off -> no mood at all (not "okay"); missing values from a CSV export are NaN
    y = context_vector({"mood": None, "days_until_exam": np.nan, "trend": "steady", "fading_concepts": np.nan,
                        "local_hour": 15})
    assert y.tolist() == [1] + [0] * 10


def test_explore_logs_the_true_odds():
    assert explore("pomodoro", 0.0, np.random.default_rng(0)) == ("pomodoro", 1.0, False)
    rng = np.random.default_rng(0)
    draws = [explore("pomodoro", 0.5, rng) for _ in range(20_000)]
    freq = pd.Series([m for m, _, _ in draws]).value_counts(normalize=True)
    props = {m: p for m, p, _ in draws}
    assert props["pomodoro"] == pytest.approx(0.5 + 0.5 / 5) and props["flashcards"] == pytest.approx(0.1)
    for m in ARMS:  # the logged propensity is the real frequency
        assert freq[m] == pytest.approx(props[m], abs=0.015)
    assert sum(props.values()) == pytest.approx(1.0)


def test_policy_never_touches_support_or_sleep_and_is_reproducible():
    p = CoachPolicy(epsilon=1.0)
    for rule in (0, 1):
        assert p.decide(rule, None, {}).method is None
    a = [p.decide(5, "flashcards", {}, seed=("ann", "2026-12-07T12:00")).method for _ in range(3)]
    assert len(set(a)) == 1  # same user + time -> same draw
    picks = {p.decide(5, "flashcards", {}, seed=("ann", i)).method for i in range(200)}
    assert picks == set(ARMS)
    assert CoachPolicy().decide(5, "flashcards", {}).policy == "rules"
    assert CoachPolicy(epsilon=0.2).name == "rules + 20% exploration"


def planted_model(best: str, n: int = 300, seed: int = 0) -> LinUCB:
    """Every method tried uniformly in random contexts; only `best` pays."""
    rng = np.random.default_rng(seed)
    m = LinUCB()
    for _ in range(n):
        x = context_vector({"mood": str(rng.choice(bandit.MOODS)), "local_hour": int(rng.integers(24))})
        a = ARMS[int(rng.integers(len(ARMS)))]
        m.update(x, a, float(a == best))
    return m


def test_linucb_learns_and_switches_only_when_sure():
    m = planted_model("mock_exam")
    x = context_vector({"mood": "okay"})
    assert m.choose(x) == "mock_exam"
    assert m.choose(x, fallback="pomodoro", caution=0.5) == "mock_exam"
    assert m.choose(x, fallback="pomodoro", margin=2.0) == "pomodoro"  # not enough better
    assert m.choose(x, fallback="pomodoro", min_n=10**6) == "pomodoro"  # not enough data behind it
    weak = planted_model("mock_exam", n=10)
    assert weak.choose(x, fallback="pomodoro", **bandit.SWITCH) == "pomodoro"  # 10 suggestions: keep the rules
    again = LinUCB.from_dict(json.loads(json.dumps(m.to_dict())))
    assert again.scores(x) == pytest.approx(m.scores(x)) and again.n == m.n
    with pytest.raises(ValueError):
        LinUCB.from_dict({**m.to_dict(), "features": ["bias"]})


def test_rewards_from_the_logs():
    def answers(user, start, results):
        return [{"user_id": user, "concept_id": "c", "timestamp": start + pd.Timedelta(minutes=i), "correct": c}
                for i, c in enumerate(results)]

    events = pd.DataFrame(
        answers("a", T - pd.Timedelta(days=1), [1, 0, 0, 0])  # 25% before
        + answers("a", T + pd.Timedelta(minutes=30), [1, 1, 0])  # 67% after the suggestion: better
        + answers("b", T + pd.Timedelta(minutes=10), [1, 1])  # only 2 answers: no session
        + answers("c", T + pd.Timedelta(hours=3), [1, 1, 1])  # too late
        + answers("d", T + pd.Timedelta(minutes=5), [0, 0, 0])  # first ever session: counts as better
        + answers("e", T - pd.Timedelta(days=1), [1, 1, 1, 1]) + answers("e", T, [1, 0, 0]))  # worse
    logs = pd.DataFrame({"user_id": list("abcdef"), "timestamp": [T] * 6})
    r = bandit.rewards_from_logs(logs, events)
    assert r.tolist() == [1.0, 0.0, 0.0, 1.0, 0.5, 0.0]
    checkins = pd.DataFrame({"user_id": ["a", "a", "e", "e"], "energy": [2, 4, 3, 2],
                             "timestamp": [T - pd.Timedelta(hours=1), T + pd.Timedelta(hours=10),
                                           T - pd.Timedelta(hours=1), T + pd.Timedelta(hours=10)]})
    r = bandit.rewards_from_logs(logs, events, checkins)
    assert r.tolist() == [1.25, 0.0, 0.0, 1.0, 0.5, 0.0]  # a's energy went up; e's went down


def test_ips_scores_policies_that_never_ran():
    """Uniform logging; only flashcards pay. IPS knows 'always flashcards' = 1 without running it."""
    rng = np.random.default_rng(0)
    n = 2000
    method = np.array([ARMS[i] for i in rng.integers(5, size=n)], object)
    logs = pd.DataFrame({"user_id": [f"u{i % 40}" for i in range(n)], "method": method, "propensity": 0.2,
                         "rule_method": "pomodoro", **{k: None for k in bandit.CONTEXT_KEYS}})
    r = (method == "flashcards").astype(float)
    assert bandit.snips(np.full(n, "flashcards", object), logs, r) == 1.0
    assert bandit.snips(np.full(n, "pomodoro", object), logs, r) == 0.0
    values = bandit.method_values(logs, pd.Series(r)).set_index("method")
    assert values.loc["flashcards", "ips_always"] == 1.0 and values["suggested"].sum() == n
    model = bandit.fit_bandit(logs, pd.Series(r))
    res = bandit.compare_policies(logs, pd.Series(r), model, n_boot=200)
    assert res["gain"] == pytest.approx(1.0) and res["gain_low"] > 0.9 and res["share_changed"] == 1.0
    assert bandit.serve_gate(n, 1600, res, simulated=False) == []
    assert any("simulated" in why for why in bandit.serve_gate(n, 1600, res, simulated=True))
    small = bandit.serve_gate(100, 10, {**res, "gain_low": -0.1}, simulated=False)
    assert len(small) == 3


def test_simulated_class_is_reproducible_and_logs_like_the_app():
    cfg = CoachSimConfig(seed=3)
    logs, events = simulate_coach(cfg)
    logs2, events2 = simulate_coach(cfg)
    pd.testing.assert_frame_equal(logs, logs2)
    pd.testing.assert_frame_equal(events, events2)
    assert 200 < len(logs) < 320 and set(logs["method"]) <= set(ARMS)
    shown_rule = logs["method"] == logs["rule_method"]
    assert logs.loc[shown_rule, "propensity"].eq(1 - 0.2 + 0.2 / 5).all()
    assert logs.loc[~shown_rule, "propensity"].eq(0.2 / 5).all() and 0.1 < (~shown_rule).mean() < 0.25
    assert logs["mood"].isna().any() and logs["mood"].notna().any()  # opted in or not
    for r in logs.head(20).to_dict("records"):  # the real coach's rules made the logged pick
        assert rule_pick(r) == (r["rule"], r["rule_method"])
    # common random numbers: the same seed meets the same situations whatever the policy
    other, _ = simulate_coach(CoachSimConfig(seed=3, epsilon=0.0), lambda ctx, rm: "flashcards")
    assert (other["method"] == "flashcards").all()
    assert other[["user_id", "timestamp", "rule"]].equals(logs[["user_id", "timestamp", "rule"]])


def test_policy_file_round_trip(tmp_path):
    assert bandit.load_coach_policy(tmp_path, 0.1).model is None
    CoachPolicy(model=planted_model("mock_exam"), info={"gain": 0.1}).save(tmp_path / bandit.MODEL_FILE)
    p = bandit.load_coach_policy(tmp_path, 0.0)
    assert p.model is not None and p.name == "learned bandit" and p.info["gain"] == 0.1
    d = p.decide(11, "pomodoro", {"mood": "okay", "local_hour": 15})
    assert (d.method, d.policy, d.propensity) == ("mock_exam", "bandit", 1.0)
    assert bandit.load_coach_policy(tmp_path, 0.0, mode="rules").model is None
    with pytest.raises(ValueError):
        CoachPolicy().save(tmp_path / "x.json")


def test_script_refuses_to_serve_simulated():
    with pytest.raises(SystemExit, match="refused"):
        coach_bandit.main(["--simulate", "--serve"])


def test_script_on_a_beta_export(tmp_path, monkeypatch):
    """A beta export (CSV, as scripts/beta_admin.py writes it) goes through the pipeline; --serve needs the gate."""
    for name in ("RESULTS", "MODELS"):
        monkeypatch.setattr(coach_bandit, name, tmp_path)
    logs, events = simulate_coach(CoachSimConfig(n_students=40, days=21, seed=1, epsilon=0.3))
    folder = tmp_path / "beta"
    folder.mkdir()
    logs.drop(columns="true_mood").to_csv(folder / "coach_log.csv", index=False)
    events.to_csv(folder / "answer_events.csv", index=False)
    assert coach_bandit.main(["--beta", str(folder), "--serve"]) == 1  # 1000+ logs needed
    md = (tmp_path / "bandit_beta.md").read_text(encoding="utf-8")
    assert "Serve?** no" in md and "logged suggestions" in md
    assert not (tmp_path / bandit.MODEL_FILE).exists()
    monkeypatch.setattr(bandit, "serve_gate", lambda *a, **k: [])
    assert coach_bandit.main(["--beta", str(folder), "--serve"]) == 0
    assert bandit.load_coach_policy(tmp_path).model is not None
