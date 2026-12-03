"""Phase 1b mood brain: states, the distress guardrail, text analysis, behaviour rules, fusion."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stressbuddies.mood.behaviour import BEHAVIOUR_FEATURES, behaviour_features, read_behaviour, train_low_energy_model
from stressbuddies.mood.fusion import fuse
from stressbuddies.mood.safety import check_distress, support_response
from stressbuddies.mood.states import EMOTION_TO_STATE, FATIGUE_WORDS, GOEMOTIONS, STATES, checkin_state, collapse
from stressbuddies.mood.text_model import LexiconMoodModel, analyze_text

TPE = "Asia/Taipei"


# ----------------------------------------------------------------------------- states
def test_every_goemotions_label_maps_to_one_of_the_five_states():
    assert len(GOEMOTIONS) == 28 and set(EMOTION_TO_STATE) == set(GOEMOTIONS)
    assert set(EMOTION_TO_STATE.values()) == set(STATES)


def test_mixed_emotions_collapse_to_the_state_the_buddy_must_notice():
    i = GOEMOTIONS.index
    assert collapse([i("joy")]) == "motivated" and collapse([i("neutral")]) == "okay"
    assert collapse([i("sadness")]) == "tired"
    assert collapse([i("joy"), i("nervousness")]) == "stressed"
    assert collapse([i("neutral"), i("annoyance")]) == "frustrated"


def test_checkin_mapping():
    assert checkin_state(energy=2, stress=2) == "tired"
    assert checkin_state(energy=2, stress=5) == "stressed"  # stress first
    assert checkin_state(energy=5, stress=1) == "motivated"
    assert checkin_state(energy=3, stress=3) == "okay"
    with pytest.raises(ValueError):
        checkin_state(0, 3)


# ----------------------------------------------------------------------------- distress guardrail
MUST_FLAG = [
    "I want to die", "i wanna die lol this homework", "I've been thinking about killing myself",
    "sometimes I think about suicide", "I don't want to live anymore", "I just want to end it all",
    "I keep hurting myself", "nobody would care if I was gone", "I can't go on like this",
    "I wish I was dead", "好想死", "我不想活了", "活著沒有意義", "想自殺", "我想傷害自己", "撐不下去了",
    "我好想消失", "活着没有意义", "累得想死",  # last one: hyperbole, flagged on purpose (conservative)
]
MUST_NOT_FLAG = [
    "This exam is killing me", "kill the process and restart", "I'm dying to know the answer",
    "dead tired after the lab", "lol I'm dead", "the deadline is tomorrow", "you killed it in the quiz!",
    "I'm tired of this question", "笑死", "累死了", "熱死了", "想死你了", "氣死我了", "這題考死我了", "死線快到了",
]


@pytest.mark.parametrize("text", MUST_FLAG)
def test_distress_check_flags_explicit_statements_even_as_hyperbole(text):
    assert check_distress(text).flagged, text


@pytest.mark.parametrize("text", MUST_NOT_FLAG)
def test_distress_check_ignores_everyday_idioms(text):
    assert not check_distress(text).flagged, (text, check_distress(text).matched)


def test_support_response_stops_tips_shows_contacts_and_never_diagnoses():
    zh, en = support_response("我不想活了"), support_response("I want to die")
    assert zh["stop_study_tips"] and en["stop_study_tips"]
    assert "安心專線" in zh["message"] and "1925" in en["message"]  # user's language first
    phones = {c["phone"] for c in zh["contacts"]}
    assert {"1925", "1995", "1980", "119"} <= phones and any("NTHU" in c["name"] for c in zh["contacts"])
    text = (zh["message"] + zh["message_other_language"]).lower()
    for word in ("depress", "disorder", "diagnos", "憂鬱症", "精神病"):
        assert word not in text


# ----------------------------------------------------------------------------- text analysis
def test_fatigue_words():
    for t in ("I'm so tired", "stayed up all night", "好累喔", "昨天熬夜", "好睏"):
        assert FATIGUE_WORDS.search(t), t
    for t in ("I'm tired of this question", "累積分數", "累計 10 題"):
        assert not FATIGUE_WORDS.search(t), t


def test_text_analysis_with_the_keyword_model():
    m = LexiconMoodModel()
    assert analyze_text("I'm so tired today", m)["state"] == "tired"
    assert analyze_text("panicking about the midterm", m)["state"] == "stressed"
    assert analyze_text("ugh, I don't get Thevenin at all", m)["state"] == "frustrated"
    assert analyze_text("ok, next question", m)["state"] == "okay"
    r = analyze_text("this exam is killing me, I want to die", m)
    assert r["distress"] and "want to die" in r["distress_matches"]
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-9


# ----------------------------------------------------------------------------- behaviour rules
NOW = pd.Timestamp("2026-12-01 15:00", tz=TPE)


def _events(sessions):
    """sessions: list of (local start time, n answers, accuracy, seconds per answer)."""
    rows = []
    for start, n, acc, rt in sessions:
        k = round(n * acc)
        for j in range(n):
            rows.append({"timestamp": (start + pd.Timedelta(minutes=j)).tz_convert("UTC"), "concept_id": f"c{j % 4}",
                         "correct": int(j < k), "response_time": rt})
    return pd.DataFrame(rows).sort_values("timestamp", ignore_index=True)


def _usual_weeks():
    """Two weeks of afternoon study (days 4-16 ago), 85% right, 10 s per answer."""
    return [(NOW.normalize() - pd.Timedelta(days=d) + pd.Timedelta(hours=16), 20, 0.85, 10.0) for d in range(4, 17)]


def test_three_late_nights_and_falling_accuracy_mean_tired():
    late = [(NOW.normalize() - pd.Timedelta(days=d) + pd.Timedelta(hours=1, minutes=30), 12, 0.5, 15.0)
            for d in (0, 1, 2)]
    r = read_behaviour(_events(_usual_weeks() + late), NOW, TPE)
    assert r.state == "tired" and r.confidence == 0.7
    assert r.signals["late_nights_7d"] == 3 and "3 late nights this week" in r.reasons


def test_a_session_across_midnight_is_one_late_night():
    start = NOW.normalize() - pd.Timedelta(days=2) + pd.Timedelta(hours=23, minutes=30)
    ev = _events([(start, 150, 0.8, 10.0)])  # 23:30 -> 02:00, local time
    assert behaviour_features(ev, NOW, TPE)["late_nights_7d"] == 1


def test_many_wrong_answers_in_a_row_mean_frustrated():
    ev = _events([*_usual_weeks(), (NOW - pd.Timedelta(hours=1), 6, 0.0, 12.0)])
    assert read_behaviour(ev, NOW, TPE).state == "frustrated"


def test_normal_studying_raises_no_flag():
    recent = [(NOW.normalize() - pd.Timedelta(days=d) + pd.Timedelta(hours=16), 20, 0.85, 10.0) for d in (1, 2)]
    r = read_behaviour(_events(_usual_weeks() + recent), NOW, TPE)
    assert r.state is None and r.signals["late_nights_7d"] == 0


def test_low_energy_model_learns_from_checkins():
    """Phase 4 path: XGBoost on behaviour features, check-ins as labels (synthetic data here)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((600, len(BEHAVIOUR_FEATURES))), columns=BEHAVIOUR_FEATURES)
    X["late_nights_7d"] = rng.integers(0, 6, 600)
    y = (X["late_nights_7d"] >= 3) ^ (rng.random(600) < 0.1)  # 10% label noise
    model = train_low_energy_model(X[:400], y[:400])
    assert roc_auc_score(y[400:], model.predict_proba(X[400:][BEHAVIOUR_FEATURES])[:, 1]) > 0.85


# ----------------------------------------------------------------------------- fusion
def test_fusion_trusts_checkin_then_chat_then_behaviour():
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    late = [(NOW.normalize() - pd.Timedelta(days=d) + pd.Timedelta(hours=1), 12, 0.5, 15.0) for d in (0, 1, 2)]
    tired_habits = read_behaviour(_events([*_usual_weeks(), *late]), NOW, TPE)
    fresh = {"timestamp": now - timedelta(hours=2), "energy": 4, "stress": 5}
    text = {"timestamp": now - timedelta(hours=1), "state": "frustrated", "confidence": 0.8}
    r = fuse(now, checkin=fresh, text=text, behaviour=tired_habits)
    assert (r.state, r.source, r.stress) == ("stressed", "checkin", 5)
    assert any("study habits suggest tired" in x for x in r.reasons)  # disagreement is explained
    stale = {**fresh, "timestamp": now - timedelta(hours=20)}
    assert fuse(now, checkin=stale, text=text, behaviour=tired_habits).source == "text"
    assert fuse(now, checkin=stale, behaviour=tired_habits).state == "tired"
    assert fuse(now).state == "okay" and fuse(now).source == "none"
    unsure = {**text, "confidence": 0.3}
    assert fuse(now, text=unsure).source == "none"
