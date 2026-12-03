import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stressbuddies.forgetting.baselines import ForgettingCurve, MeanBaseline
from stressbuddies.forgetting.features import PORTABLE_FEATURES, make_features, monotone_constraints
from stressbuddies.forgetting.hlr import HalfLifeRegression
from stressbuddies.forgetting.predictor import HLRRecallModel, LGBMRecallModel, load_recall_model
from stressbuddies.forgetting.scheduler import days_until_threshold, hlr_interval_days
from stressbuddies.metrics import auc_from_counts, log_loss, recall_metrics


def synthetic(n=20_000, theta=(2.0, 0.8, -0.6), seed=0):
    rng = np.random.default_rng(seed)
    right = rng.integers(0, 15, n)
    wrong = rng.integers(0, 6, n)
    h = 2.0 ** (theta[0] + theta[1] * np.sqrt(1 + right) + theta[2] * np.sqrt(1 + wrong))
    delta = rng.exponential(5.0, n) + 0.01
    p = 2.0 ** (-delta / h)
    return pd.DataFrame({"history_correct": right, "history_wrong": wrong, "history_seen": right + wrong,
                         "delta_days": delta, "p_recall": p,
                         "session_seen": 1, "session_correct": rng.binomial(1, p), "lexeme": 0})


def with_user_state(df, n=300, c=270, item_n=1000, item_c=880, n_20=20, c_20=18, n_100=100, c_100=90):
    """Add the user / item / recent-form count columns the portable features need."""
    return df.assign(user_prior_n=n, user_prior_c=c, item_prior_n=item_n, item_prior_c=item_c,
                     user_n_last20=n_20, user_c_last20=c_20, user_n_last100=n_100, user_c_last100=c_100)


def test_hlr_recovers_true_weights_on_noise_free_data():
    m = HalfLifeRegression(alpha=0.0, l2=0.0, use_lexemes=False, max_iter=500).fit(synthetic())
    assert np.allclose(m.theta_, [2.0, 0.8, -0.6], atol=0.05), m.theta_


def test_hlr_logloss_objective_also_recovers_weights():
    m = HalfLifeRegression(objective="logloss", l2=0.0, use_lexemes=False, max_iter=500).fit(synthetic())
    assert np.allclose(m.theta_, [2.0, 0.8, -0.6], atol=0.05), m.theta_
    assert m.dense_weights()["sqrt_wrong"] < 0  # more mistakes -> shorter half-life


def test_hlr_word_weights_capture_hard_words():
    df = synthetic(seed=1)
    df["lexeme"] = np.arange(len(df)) % 2  # word 1 is forgotten 4x faster
    df.loc[df["lexeme"] == 1, "p_recall"] = df.loc[df["lexeme"] == 1, "p_recall"] ** 4
    m = HalfLifeRegression(alpha=0.0, l2=0.0, max_iter=500).fit(df)
    w = m.word_weights()
    assert w.loc[1] - w.loc[0] == pytest.approx(-2.0, abs=0.15)  # 4x faster = 2 halvings


@pytest.mark.parametrize("objective", ["paper", "logloss"])
def test_hlr_torch_backend_matches_numpy_reference(objective):
    """The fast PyTorch objective (GPU or multi-core CPU) gives the same loss and gradient as NumPy."""
    df = synthetic(n=5_000, seed=4)
    df["lexeme"] = np.arange(len(df)) % 7
    theta = np.random.default_rng(0).normal(0, 0.5, 3 + 7)
    m = HalfLifeRegression(alpha=0.01, l2=1e-3, objective=objective)
    ref_loss, ref_grad = m.objective_for(df, backend="numpy")[0](theta)
    loss, grad = m.objective_for(df, backend="cpu")[0](theta)
    assert loss == pytest.approx(ref_loss, rel=1e-10)
    assert np.allclose(grad, ref_grad, rtol=1e-8, atol=1e-12)
    fast = HalfLifeRegression(alpha=0.0, l2=0.0, use_lexemes=False, max_iter=500, backend="cpu").fit(synthetic())
    assert np.allclose(fast.theta_, [2.0, 0.8, -0.6], atol=0.05)


def test_metrics_match_sklearn_on_expanded_answers():
    rng = np.random.default_rng(0)
    seen = rng.integers(1, 5, 300)
    correct = rng.binomial(seen, 0.7)
    p = rng.random(300)
    y = np.concatenate([np.r_[np.ones(c), np.zeros(s - c)] for s, c in zip(seen, correct, strict=True)])
    s = np.repeat(p, seen)
    assert auc_from_counts(correct, seen, p) == pytest.approx(roc_auc_score(y, s))
    assert log_loss(correct / seen, p, weight=seen) == pytest.approx(log_loss(y, s))


def test_baselines_fit_reasonable_values():
    df = synthetic()
    assert MeanBaseline().fit(df).predict(df[:3]) == pytest.approx([df["p_recall"].mean()] * 3)
    curve = ForgettingCurve().fit(df)
    assert 0 < curve.a_ <= 1 and curve.half_life_ > 0
    assert recall_metrics(df, curve.predict(df))["log_loss"] < recall_metrics(
        df, MeanBaseline().fit(df).predict(df))["log_loss"]


def test_scheduler_matches_hlr_closed_form():
    model = HLRRecallModel({"bias": 2.0, "sqrt_right": 0.5, "sqrt_wrong": -0.4})
    state = synthetic(n=50).drop(columns="p_recall")
    got = days_until_threshold(model.predict, state, threshold=0.9)
    expected = hlr_interval_days(model.half_life(state), 0.9)
    assert np.allclose(got, expected, rtol=0.01)


def test_relative_threshold_never_schedules_earlier():
    model = HLRRecallModel({"bias": 2.0, "sqrt_right": 0.5, "sqrt_wrong": -0.4})
    state = synthetic(n=50).drop(columns="p_recall")
    absolute = days_until_threshold(model.predict, state)
    relative = days_until_threshold(model.predict, state, relative=True)
    assert np.all(relative >= absolute * 0.99)


def test_features_and_monotone_constraints():
    df = with_user_state(synthetic(n=10), n=0, c=0, item_n=100, item_c=50, n_20=0, c_20=0, n_100=10, c_100=4)
    X = make_features(df, prior_mean=0.9)
    assert list(X.columns) == PORTABLE_FEATURES
    assert np.allclose(X["user_prior_acc"], 0.9)  # no history -> the prior
    assert np.allclose(X["user_acc_last20"], 0.9)
    assert np.allclose(X["item_prior_acc"], (50 + 20 * 0.9) / 120)
    assert np.allclose(X["user_acc_last100"], (4 + 20 * 0.9) / 30)
    rules = dict(zip(PORTABLE_FEATURES, monotone_constraints(PORTABLE_FEATURES), strict=True))
    assert rules["delta_days"] == -1 and rules["history_wrong"] == -1
    assert rules["history_correct"] == rules["user_prior_acc"] == rules["item_prior_acc"] == +1
    assert rules["user_acc_last20"] == rules["user_acc_last100"] == +1
    assert "history_seen" not in PORTABLE_FEATURES  # = right + wrong; would let trees dodge the rules


def test_load_recall_model_falls_back_without_artifacts(tmp_path):
    m = load_recall_model(tmp_path)
    assert isinstance(m, HLRRecallModel) and m.source == "built-in default"


def test_trained_portable_model_is_monotone_in_time():
    from stressbuddies.paths import MODELS
    if not (MODELS / "forgetting_lgbm_portable.txt").exists():
        pytest.skip("run scripts/train_forgetting.py first")
    m = load_recall_model(MODELS)
    assert isinstance(m, LGBMRecallModel)
    base = with_user_state(synthetic(n=200))
    grid = np.geomspace(0.001, 365, 40)
    curves = np.stack([m.predict(base.assign(delta_days=t)) for t in grid], axis=1)
    assert np.all(np.diff(curves, axis=1) <= 1e-9)


def test_trained_portable_model_rewards_right_answers():
    """One more right answer never lowers predicted recall (e.g. 2/2 right is never worse than 1/1)."""
    from stressbuddies.paths import MODELS
    if not (MODELS / "forgetting_lgbm_portable.txt").exists():
        pytest.skip("run scripts/train_forgetting.py first")
    m = load_recall_model(MODELS)
    base = with_user_state(synthetic(n=300, seed=3), c=250, item_n=800, item_c=700)
    more_right = base.assign(history_correct=base["history_correct"] + 1, history_seen=base["history_seen"] + 1)
    assert np.all(m.predict(more_right) >= m.predict(base) - 1e-9)
    better_form = base.assign(user_c_last100=base["user_c_last100"] + 5)  # better recent form never hurts
    assert np.all(m.predict(better_form) >= m.predict(base) - 1e-9)
