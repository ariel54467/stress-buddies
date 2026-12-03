import numpy as np
import pandas as pd

from stressbuddies.tracing.bkt import BKT, MASTERY_THRESHOLD, BKTParams, PersonalPrior, fit_concept


def simulate(p: BKTParams, n_students=3000, length=20, seed=0, vary_length=False):
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_students):
        know = rng.random() < p.prior
        n = rng.integers(2, length + 1) if vary_length else length
        s = []
        for _ in range(n):
            s.append(int(rng.random() < (1 - p.slip if know else p.guess)))
            if not know and rng.random() < p.learn:
                know = True
        seqs.append(np.array(s, np.int8))
    return seqs


def test_update_matches_hand_calculation():
    p = BKTParams(prior=0.3, learn=0.2, guess=0.25, slip=0.1)
    post_right = 0.3 * 0.9 / (0.3 * 0.9 + 0.7 * 0.25)
    post_wrong = 0.3 * 0.1 / (0.3 * 0.1 + 0.7 * 0.75)
    assert np.isclose(p.update(0.3, 1), post_right + (1 - post_right) * 0.2)
    assert np.isclose(p.update(0.3, 0), post_wrong + (1 - post_wrong) * 0.2)
    assert np.isclose(p.p_correct(0.3), 0.3 * 0.9 + 0.7 * 0.25)


def test_em_recovers_known_parameters():
    true = BKTParams(prior=0.3, learn=0.15, guess=0.2, slip=0.1)
    fit, _ = fit_concept(simulate(true))
    for k in ("prior", "learn", "guess", "slip"):
        assert abs(getattr(fit, k) - getattr(true, k)) < 0.03, (k, fit)


def test_em_handles_mixed_sequence_lengths():
    true = BKTParams(prior=0.5, learn=0.2, guess=0.15, slip=0.05)
    fit, _ = fit_concept(simulate(true, n_students=4000, length=60, vary_length=True, seed=1))
    for k in ("prior", "learn", "guess", "slip"):
        assert abs(getattr(fit, k) - getattr(true, k)) < 0.04, (k, fit)


def test_predictions_only_use_the_past():
    events = pd.DataFrame({"user_id": [1] * 4 + [2] * 3, "concept_id": ["a"] * 7,
                           "timestamp": [1, 2, 3, 4, 1, 2, 3], "correct": [1, 0, 1, 1, 0, 0, 1]})
    m = BKT()
    m.params = {"a": BKTParams(prior=0.4, learn=0.1, guess=0.2, slip=0.1)}
    p1 = m.predict(events)
    events2 = events.copy()
    events2.loc[3, "correct"] = 0  # change the LAST answer of student 1
    p2 = m.predict(events2)
    assert np.allclose(p1, p2)  # no prediction may depend on its own or a later answer
    assert np.isclose(p1[0], m.params["a"].p_correct(0.4))


def test_unknown_concept_uses_default_and_mastery_rises_with_right_answers():
    m = BKT()
    m.default = BKTParams(prior=0.3, learn=0.1, guess=0.2, slip=0.1)
    assert m.params_for("never-seen")[1] == "default"
    final, traj = m.mastery([1, 1, 1, 1], "never-seen")
    assert np.all(np.diff(traj) > 0) and final > 0.9


def test_personal_prior_is_neutral_for_average_and_capped_for_strong_students():
    pp = PersonalPrior(b_user=3.0, b_item=4.0, cap=0.85, population_accuracy=0.66)
    base = 0.55
    assert np.isclose(pp.start(base, 0, 0, 0, 0), base)  # no data -> the base prior
    assert np.isclose(pp.start(base, 1000, 660, 500, 330), base, atol=1e-6)  # average student, average concept
    strong = pp.start(base, 200, 180, 300, 260)  # 90% elsewhere, easy concept
    weak = pp.start(base, 200, 80, 300, 120)  # 40% elsewhere, hard concept
    assert strong == 0.85 and weak < 0.1
    m = BKT()
    m.default = BKTParams(prior=base, learn=0.08, guess=0.3, slip=0.1)
    # even the strongest start needs right answers on the concept itself before "mastered"
    one_right, _ = m.mastery([1], "new-concept", start=strong)
    coin_flips, _ = m.mastery([0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0], "new-concept", start=strong)
    assert one_right < MASTERY_THRESHOLD and coin_flips < MASTERY_THRESHOLD
    assert m.mastery([1, 1], "new-concept", start=strong)[0] >= MASTERY_THRESHOLD
    # the same answers count for less from a weak start
    assert m.mastery([1, 1], "new-concept", start=weak)[0] < m.mastery([1, 1], "new-concept", start=strong)[0]


def test_new_concept_mode_uses_default_parameters_and_personal_starts():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(60):
        skill = 0.85 if u < 30 else 0.45  # strong and weak students
        for t, c in enumerate(["a"] * 8 + ["b"] * 8):
            rows.append((u, c, t, int(rng.random() < skill)))
    ev = pd.DataFrame(rows, columns=["user_id", "concept_id", "timestamp", "correct"])
    m = BKT().fit(ev)
    same = m.predict_as_new_concepts(ev, classmates=ev)
    personal = m.predict_as_new_concepts(ev, classmates=ev, personal=PersonalPrior())
    first_b = ev.index[(ev["concept_id"] == "b") & (ev["timestamp"] == 8)]
    # first answer on concept b: same start for all vs. strong students start higher
    assert np.ptp(same[first_b]) < 1e-12
    assert personal[first_b[:30]].mean() > personal[first_b[30:]].mean()


def test_saved_default_prior_does_not_call_a_coin_flip_mastered():
    """Regression: new (EECS) concepts use the default prior; 7 right out of 14 must not be 'mastered'."""
    import pytest

    from stressbuddies.paths import MODELS
    if not (MODELS / "bkt_params.json").exists():
        pytest.skip("run scripts/train_tracing.py first")
    m = BKT.load(MODELS / "bkt_params.json")
    half_right, _ = m.mastery([0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0], "an-eecs-concept")
    three_in_a_row, _ = m.mastery([1, 1, 1], "an-eecs-concept")
    assert half_right < MASTERY_THRESHOLD <= three_in_a_row
