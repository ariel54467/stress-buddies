import numpy as np
import pandas as pd

from stressbuddies.data.assistments import to_events, user_split
from stressbuddies.data.duolingo import part_of_speech, time_split
from stressbuddies.events import RECENT_FEATURES, concept_state, last_k_counts, prior_counts, training_rows


def test_part_of_speech_parsing():
    assert part_of_speech("lernt/lernen<vblex><pri><p3><sg>") == "vblex"
    assert part_of_speech("<*sf>/ein<det><ind><*gndr><*numb>") == "det"
    assert part_of_speech("weird") == "unk"


def test_prior_counts_use_only_strictly_earlier_rows():
    key = np.array(["a", "a", "a", "b", "a"])
    ts = np.array([1, 2, 2, 2, 5])  # rows 1 and 2 share a timestamp (same session)
    n = np.array([2, 3, 1, 4, 1])
    c = np.array([1, 3, 0, 4, 1])
    pn, pc = prior_counts(key, ts, n, c)
    assert list(pn) == [0, 2, 2, 0, 6]
    assert list(pc) == [0, 1, 1, 0, 4]


def test_last_k_counts_cover_the_most_recent_strictly_earlier_answers():
    key = np.array(["a", "a", "a", "a", "b", "a", "a"])
    ts = np.array([0, 50, 100, 100, 100, 160, 200])  # rows 2 and 3 tie; "b" is another user
    n = np.array([1, 2, 4, 8, 16, 32, 1])
    c = np.array([1, 1, 4, 0, 16, 30, 1])
    kn, kc = last_k_counts(key, ts, n, c, k=10)
    # t=160: needs >= 10 answers -> the two t=100 rows (4 + 8 = 12), not the older ones
    # t=200: the t=160 row alone holds 32 >= 10 answers
    assert list(kn) == [0, 1, 3, 3, 0, 12, 32]
    assert list(kc) == [0, 1, 2, 2, 0, 4, 30]
    kn, _ = last_k_counts(key, ts, n, c, k=1000)  # fewer than k answers -> everything earlier
    assert list(kn) == [0, 1, 3, 3, 0, 15, 47]


def test_time_split_never_puts_the_future_in_training():
    rows = pd.DataFrame({"timestamp": np.arange(1000), "user": np.r_[np.zeros(900), np.ones(100)].astype(int)})
    train, val, test, _cut = time_split(rows)
    assert train["timestamp"].max() < val["timestamp"].min() <= val["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(val) + len(test) == 1000
    assert not test["user_in_train"].all()  # user 1 only appears at the end


def test_assistments_strict_merges_multi_skill_answers():
    raw = pd.DataFrame({
        "order_id": [10, 10, 11, 12], "user_id": [1, 1, 1, 2], "problem_id": [5, 5, 6, 5],
        "original": 1, "correct": [1, 1, 0, 1], "attempt_count": 1, "ms_first_response": [1000, 1000, 2500, 800],
        "skill_id": pd.array(["24", "10", "10", None], dtype="string"),
        "skill_name": pd.array(["B", "A", "A", None], dtype="string"),
        "answer_type": "algebra", "opportunity": 1})
    strict, concepts = to_events(raw, "strict")
    assert list(strict["concept_id"]) == ["10_24", "10"] and len(strict) == 2  # row without skill dropped
    assert set(concepts["concept_id"]) == {"10_24", "10"}
    expanded, _ = to_events(raw, "expanded")
    assert len(expanded) == 3
    assert strict["response_time"].tolist() == [1.0, 2.5]


def test_user_split_is_disjoint_and_complete():
    ev = pd.DataFrame({"user_id": np.repeat(np.arange(100), 3)})
    split = user_split(ev)
    per_user = ev.assign(split=split).groupby("user_id")["split"].nunique()
    assert (per_user == 1).all() and split.notna().all()
    assert set(split) == {"train", "val", "test"}


def _log():
    t = pd.Timestamp("2026-12-01", tz="UTC")
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u1", "u1"],
        "concept_id": ["a", "a", "a", "b", "a"],
        "timestamp": [t, t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=2), t + pd.Timedelta(hours=3),
                      t + pd.Timedelta(days=2)],
        "correct": [1, 0, 1, 1, 1], "response_time": 2.0})


def test_training_rows_are_causal_reviews_only():
    rows = training_rows(_log())
    assert len(rows) == 2  # first exposures (u1/a, u2/a, u1/b) are not reviews
    last = rows.iloc[-1]
    assert (last["history_seen"], last["history_correct"], last["history_wrong"]) == (2, 1, 1)
    assert last["user_prior_n"] == 3 and last["user_prior_c"] == 2
    assert last["item_prior_n"] == 3 and last["item_prior_c"] == 2
    assert np.isclose(last["delta_days"], 2 - 1 / 24)


def test_concept_state_matches_training_rows_at_the_same_moment():
    log = _log()
    final = log.iloc[-1]
    before = log.iloc[:-1]
    user_ev = before[before["user_id"] == "u1"]
    stats = before.groupby("concept_id")["correct"].agg(n="size", c="sum").reset_index()
    state = concept_state(user_ev, stats, final["timestamp"]).loc["a"]
    expected = training_rows(log).iloc[-1]
    for col in ("delta_days", "history_seen", "history_correct", "user_prior_n", "user_prior_c",
                "item_prior_n", "item_prior_c", *RECENT_FEATURES):
        assert np.isclose(state[col], expected[col]), col
    assert (state["user_n_last20"], state["user_c_last20"]) == (3, 2)  # u1's 3 earlier answers


def test_training_rows_handle_identical_timestamps():
    """Bulk imports can repeat a timestamp; 'previous answer' must still be strictly earlier."""
    t = pd.Timestamp("2026-12-01", tz="UTC")
    log = pd.DataFrame({"user_id": "u", "concept_id": "a", "correct": [1, 0, 1, 1],
                        "timestamp": [t, t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=1),
                                      t + pd.Timedelta(hours=3)], "response_time": 1.0})
    rows = training_rows(log)
    assert list(rows["history_seen"]) == [1, 1, 3]  # the two tied answers don't see each other
    assert np.allclose(rows["delta_days"], [1 / 24, 1 / 24, 2 / 24])
