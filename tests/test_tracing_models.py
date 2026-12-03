import numpy as np
import pandas as pd

from stressbuddies.tracing.dkt import DKT, make_windows
from stressbuddies.tracing.pfa import PFA, ConceptAverage, past_counts
from stressbuddies.tracing.weak_spots import weak_spots


def toy_events(n_users=60, n_steps=30, seed=0):
    """Students who get better at concept 'b' after practising 'a' (something DKT can learn)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        skill = rng.random()
        for t in range(n_steps):
            c = "a" if t % 2 == 0 else "b"
            p = 0.2 + 0.7 * min(1.0, skill + t / n_steps) if c == "b" else 0.6
            rows.append((u, c, t, int(rng.random() < p)))
    return pd.DataFrame(rows, columns=["user_id", "concept_id", "timestamp", "correct"])


def test_past_counts_are_causal():
    ev = pd.DataFrame({"user_id": [1, 1, 1, 2], "concept_id": ["a", "a", "a", "a"],
                       "timestamp": [3, 1, 2, 1], "correct": [1, 1, 0, 1]})
    succ, fail = past_counts(ev)
    assert list(succ) == [1, 0, 1, 0] and list(fail) == [1, 0, 0, 0]


def test_pfa_and_average_baselines_run():
    ev = toy_events()
    assert ConceptAverage().fit(ev).predict(ev.head(2)).shape == (2,)
    p = PFA().fit(ev).predict(ev)
    assert p.min() > 0 and p.max() < 1


def test_windows_predict_every_answer_but_the_first_exactly_once():
    ev = toy_events(n_users=3, n_steps=25)
    wins = make_windows(ev, {"a": 0, "b": 1}, max_len=10)
    targets = np.concatenate([w[2][1:] for w in wins])
    firsts = ev.groupby("user_id").head(1).index
    assert len(targets) == len(set(targets)) == len(ev) - len(firsts)
    assert not set(targets) & set(firsts)


def test_dkt_learns_on_toy_data_and_masks_first_answers():
    ev = toy_events(n_users=120)
    train, val = ev[ev["user_id"] < 90], ev[ev["user_id"] >= 90]
    dkt = DKT(hidden=16, emb_dim=8, epochs=8, patience=8, batch_size=16, max_len=12, lr=1e-2, device="cpu")
    dkt.fit(train, val, concepts=["a", "b"], verbose=False)
    _p, mask = dkt.predict(val.reset_index(drop=True))
    assert mask.sum() == len(val) - val["user_id"].nunique()
    assert dkt.best_val_auc_ > 0.55  # better than coin flipping
    mv = dkt.mastery_vector(val[val["user_id"] == 100])
    assert set(mv.index) == {"a", "b"} and mv.between(0, 1).all()


def test_weak_spots_ordering():
    ws = weak_spots({"opamps": 0.5, "units": 0.2}, {"opamps": 40, "units": 5, "fourier": 30},
                    recall={"opamps": 0.8}, top_k=None)
    assert list(ws["concept_id"]) == ["fourier", "opamps", "units"]
    assert np.isclose(ws.loc[ws["concept_id"] == "opamps", "score"].item(), 40 * (1 - 0.5 * 0.8))
