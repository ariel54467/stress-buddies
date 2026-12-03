"""Phase 4b: the retraining pipeline, dry-run on SIMULATED students (stressbuddies/simulation.py).

The real beta data doesn't exist yet; these tests check the plumbing and the rules: time split, every
model scored on the same answers, the own-data model only served when it wins on real data, and the API
picking it up."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from scripts import retrain_own_data
from stressbuddies import retrain
from stressbuddies.forgetting.predictor import LGBM_FILE, LGBM_META, OWN_FILE, OWN_META, load_recall_model
from stressbuddies.paths import MODELS
from stressbuddies.simulation import SimConfig, deck_concepts, simulate

pytestmark = pytest.mark.skipif(not (MODELS / LGBM_FILE).exists(), reason="needs the served forgetting model")


@pytest.fixture(scope="module")
def sim():
    events, truth = simulate(SimConfig(seed=0))
    return events, truth


def test_simulation_is_a_plausible_class(sim):
    events, _truth = sim
    assert list(events.columns) == ["user_id", "concept_id", "timestamp", "correct", "response_time"]
    assert events["user_id"].nunique() == 15 and set(events["concept_id"]) <= set(deck_concepts())
    assert 0.45 < events["correct"].mean() < 0.8  # a hard course, not a guessing game
    assert events["timestamp"].is_monotonic_increasing
    again, _ = simulate(SimConfig(seed=0))
    pd.testing.assert_frame_equal(events, again)  # reproducible
    assert len(deck_concepts()) == len(set(deck_concepts())) >= 30


def test_time_split_never_trains_on_the_future(sim):
    split = retrain.time_split(sim[0])
    assert split.train["timestamp"].max() < split.val_start <= split.val["timestamp"].min()
    assert split.val["timestamp"].max() < split.test_start <= split.test["timestamp"].min()
    assert (split.test["history_seen"] > 0).all()  # only reviews: there is something to remember


def test_own_model_learns_the_steeper_forgetting(sim):
    split = retrain.time_split(sim[0])
    public = retrain.LGBMRecallModel.load(MODELS)
    res = retrain.compare_forgetting(split, public)
    t = res.table.set_index("model")
    assert len(t) == 5 and t["test_log_loss"].notna().all()
    own = t.loc["Own LightGBM (our answers only)"]
    pub = t.loc["Public LightGBM (Duolingo, served now)"]
    assert own["test_log_loss"] < pub["test_log_loss"] and own["test_AUC"] > pub["test_AUC"]
    assert t.loc["Always predict the average", "test_AUC"] == 0.5
    # the own model's predicted recall falls with time since the review (monotone constraint)
    state = split.test.iloc[[0] * 5].copy()
    state["delta_days"] = [0.5, 1, 3, 7, 14]
    p = res.predictors["Own LightGBM (our answers only)"](state)
    assert np.all(np.diff(p) <= 1e-9)
    s = res.schedule
    assert set(s["rule"]) == {"recall < 90%", "lost 10% of it"} and len(s) == 6
    rel = s[s["rule"] == "lost 10% of it"].set_index("model")["median days"]
    assert rel["Own LightGBM (our answers only)"] < rel["Public LightGBM (Duolingo, served now)"]


def test_bkt_comparison(sim):
    events = sim[0]
    split = retrain.time_split(events)
    from stressbuddies.tracing.bkt import BKT

    out = retrain.compare_bkt(events, BKT.load(MODELS / "bkt_params.json"), split.val_start, split.test_start)
    assert len(out) == 2 and out["test_AUC"].between(0.5, 1).all() and (out["test_answers"] > 100).all()


def test_script_writes_reports_and_never_serves_simulated(tmp_path, monkeypatch):
    for name in ("RESULTS", "FIGURES", "MODELS"):
        monkeypatch.setattr(retrain_own_data, name, tmp_path)
    for f in (LGBM_FILE, LGBM_META, "bkt_params.json"):
        shutil.copy(MODELS / f, tmp_path / f)
    assert retrain_own_data.main(["--simulate", "--seeds", "2", "--serve"]) == 0
    md = (tmp_path / "retrain_simulated.md").read_text(encoding="utf-8")
    assert "SIMULATED" in md and "never serve a model trained on simulated students" in md
    assert (tmp_path / "p4b_simulated_forgetting.png").stat().st_size > 10_000
    assert not (tmp_path / OWN_FILE).exists()


def test_real_events_csv_and_serving_rules(tmp_path, monkeypatch, sim):
    """A beta export (CSV) goes through the same pipeline; --serve needs a win AND enough data."""
    for name in ("RESULTS", "FIGURES", "MODELS"):
        monkeypatch.setattr(retrain_own_data, name, tmp_path)
    for f in (LGBM_FILE, LGBM_META, "bkt_params.json"):
        shutil.copy(MODELS / f, tmp_path / f)
    events = sim[0].assign(timestamp=sim[0]["timestamp"].map(lambda t: t.isoformat()))
    csv = tmp_path / "answer_events.csv"
    events.to_csv(csv, index=False)
    monkeypatch.setattr(retrain, "MIN_ROWS_TO_SERVE", 10**6)
    retrain_own_data.main(["--events", str(csv), "--serve"])
    assert "fewer than" in (tmp_path / "retrain_own_data.md").read_text(encoding="utf-8")
    assert not (tmp_path / OWN_FILE).exists()
    monkeypatch.setattr(retrain, "MIN_ROWS_TO_SERVE", 100)
    retrain_own_data.main(["--events", str(csv), "--serve"])
    assert (tmp_path / OWN_FILE).exists() and json.loads((tmp_path / OWN_META).read_text())["serve"] is True
    # the API's loader now prefers it, unless told to use the public one
    assert load_recall_model(tmp_path).kind == "lightgbm-own-data"
    monkeypatch.setenv("STRESSBUDDIES_FORGETTING", "public")
    assert load_recall_model(tmp_path).kind == "lightgbm-portable"


def test_too_little_data_is_reported(tmp_path, monkeypatch, sim):
    monkeypatch.setattr(retrain_own_data, "RESULTS", tmp_path)
    tiny = sim[0].head(60).assign(timestamp=lambda d: d["timestamp"].map(lambda t: t.isoformat()))
    csv = tmp_path / "tiny.csv"
    tiny.to_csv(csv, index=False)
    assert retrain_own_data.main(["--events", str(csv)]) == 1


def test_served_bkt_is_scored_like_the_app_without_the_students_own_answers(sim, monkeypatch):
    """fix/p4b-bkt-leave-one-out: "classmates" for a student's personal start must not contain that
    student's own answers (the API uses item_stats(exclude_user=...)); the first version passed everyone's."""
    from stressbuddies.tracing.bkt import BKT

    events = sim[0]
    split = retrain.time_split(events)
    seen = []
    original = BKT.predict_as_new_concepts

    def spy(self, ev, classmates, personal=None):
        seen.append((set(ev["user_id"]), set(classmates["user_id"])))
        return original(self, ev, classmates, personal)

    monkeypatch.setattr(BKT, "predict_as_new_concepts", spy)
    retrain.compare_bkt(events, BKT.load(MODELS / "bkt_params.json"), split.val_start, split.test_start)
    assert len(seen) == events["user_id"].nunique()
    assert all(len(users) == 1 and not users & mates for users, mates in seen)
