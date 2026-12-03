"""End-to-end tests of the FastAPI service (SQLite by default; set TEST_DATABASE_URL for Postgres)."""

import os
import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from api.db import AnswerEvent
from api.main import create_app
from api.settings import Settings
from stressbuddies.events import training_rows
from stressbuddies.paths import MODELS

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _url(tmp_path) -> str:
    return os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(database_url=_url(tmp_path), models_dir=MODELS))) as c:
        yield c


@pytest.fixture
def ids():
    """Unique user/concept names so tests never see each other's data (also on a shared Postgres)."""
    tag = uuid.uuid4().hex[:8]
    return lambda name: f"{name}-{tag}"


def log(client, user, concept, correct, when, rt=3.0):
    r = client.post("/log_answer", json={"user_id": user, "concept_id": concept, "correct": correct,
                                         "response_time": rt, "timestamp": when.isoformat()})
    assert r.status_code == 201, r.text
    return r.json()


def test_health_reports_models_and_database(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["recall_threshold"] == 0.9
    assert {"forgetting", "knowledge_tracing"} <= set(body["models"])


def test_log_answer_returns_recall_mastery_and_next_review(client, ids):
    body = log(client, ids("u"), ids("op-amps"), True, T0)
    assert body["event_id"] > 0
    assert 0 < body["p_recall_now"] < 1 and 0 < body["mastery"] < 1
    assert datetime.fromisoformat(body["timestamp"]) == T0
    assert datetime.fromisoformat(body["next_review_at"]) >= T0


def test_bad_input_is_rejected(client, ids):
    assert client.post("/log_answer", json={"user_id": ids("u"), "concept_id": "x"}).status_code == 422
    assert client.post("/log_answer", json={"user_id": "", "concept_id": "x", "correct": True}).status_code == 422
    assert client.post("/log_answer", json={"user_id": "u", "concept_id": "x", "correct": True,
                                            "response_time": -1}).status_code == 422


def test_recall_fades_with_time_and_unknown_concepts_404(client, ids):
    user, concept = ids("u"), ids("laplace")
    for i, ok in enumerate([True, False, True]):
        log(client, user, concept, ok, T0 + timedelta(hours=i))
    p = [client.get("/predict_recall", params={"user_id": user, "concept_id": concept,
                                               "at": (T0 + timedelta(days=d)).isoformat()}).json()["p_recall"]
         for d in (1, 7, 60)]
    assert p[0] >= p[1] >= p[2]
    r = client.get("/predict_recall", params={"user_id": user, "concept_id": concept, "at": T0.isoformat()})
    assert r.json()["n_answers"] == 1  # only answers up to `at` count
    assert client.get("/predict_recall", params={"user_id": user, "concept_id": "nope"}).status_code == 404


def test_next_reviews_are_sorted_and_flag_due_items(client, ids):
    user = ids("u")
    for c, answers in {"easy": [1, 1, 1, 1, 1], "shaky": [1, 0, 0, 1, 0], "new": [1]}.items():
        for i, ok in enumerate(answers):
            log(client, user, ids(c), bool(ok), T0 + timedelta(minutes=10 * i))
    at = T0 + timedelta(days=30)
    body = client.get("/next_reviews", params={"user_id": user, "at": at.isoformat(),
                                               "horizon_days": 400}).json()
    times = [datetime.fromisoformat(i["next_review_at"]) for i in body["items"]]
    assert len(times) == 3 and times == sorted(times)
    for item, t in zip(body["items"], times, strict=True):
        assert item["due"] == (t <= at)
    by_id = {i["concept_id"]: i for i in body["items"]}
    shaky, easy = by_id[ids("shaky")], by_id[ids("easy")]
    assert shaky["due"]  # 3 wrong out of 5, a month ago -> review it
    assert shaky["p_recall_now"] < easy["p_recall_now"]
    assert shaky["next_review_at"] <= easy["next_review_at"]


def test_mastery_rises_with_correct_answers(client, ids):
    user = ids("u")
    for i in range(6):
        log(client, user, ids("good"), True, T0 + timedelta(minutes=i))
        log(client, user, ids("bad"), False, T0 + timedelta(minutes=i))
    items = {i["concept_id"]: i for i in client.get("/mastery", params={"user_id": user}).json()["items"]}
    assert items[ids("good")]["mastery"] > 0.9 > 0.5 > items[ids("bad")]["mastery"]
    assert items[ids("good")]["mastered"] and not items[ids("bad")]["mastered"]
    assert items[ids("good")]["accuracy"] == 1.0
    one = client.get("/mastery", params={"user_id": user, "concept_id": ids("bad")}).json()["items"]
    assert len(one) == 1
    assert client.get("/mastery", params={"user_id": user, "concept_id": "nope"}).status_code == 404


def test_new_concepts_start_from_the_students_record_elsewhere(client, ids):
    """Same 2 right answers on a new concept: a student who does well elsewhere ends up higher."""
    if client.app.state.brain.bkt.personal is None:
        pytest.skip("saved BKT model has no personal prior; run scripts/train_tracing.py")
    mastery = {}
    for name, n_right in (("strong", 9), ("weak", 3)):
        user = ids(name)
        for i in range(10):
            log(client, user, ids(f"warmup{i % 3}"), i < n_right, T0 + timedelta(minutes=i))
        for i in range(2):
            log(client, user, ids("fourier"), True, T0 + timedelta(hours=1, minutes=i))
        item = client.get("/mastery", params={"user_id": user, "concept_id": ids("fourier")}).json()["items"][0]
        assert item["params"] == "personal"
        mastery[name] = item["mastery"]
    assert mastery["strong"] > mastery["weak"]


def test_weak_spots_rank_low_mastery_and_high_weight_first(client, ids):
    user = ids("u")
    for i in range(4):
        log(client, user, ids("strong"), True, T0 + timedelta(minutes=i))
        log(client, user, ids("weak"), i == 0, T0 + timedelta(minutes=i))
    body = client.post("/weak_spots", json={
        "user_id": user, "top_k": 3,
        "exam_weights": {ids("strong"): 10, ids("weak"): 30, ids("unstudied"): 20}}).json()
    order = [i["concept_id"] for i in body["items"]]
    assert order[0] == ids("weak") and order[-1] == ids("strong")
    assert body["items"][1]["mastery"] == 0.0  # never practised


def test_events_are_stored_in_dataset_format(client, ids):
    user, concept = ids("u"), ids("kcl")
    naive = datetime(2026, 12, 1, 12, 0)  # no timezone -> treated as UTC
    for i in range(3):
        client.post("/log_answer", json={"user_id": user, "concept_id": concept, "correct": i != 1,
                                         "timestamp": (naive + timedelta(hours=i)).isoformat()})
    brain = client.app.state.brain
    with brain.db.Session() as s:
        rows = s.execute(select(AnswerEvent).where(AnswerEvent.user_id == user)).scalars().all()
    df = pd.DataFrame([{"user_id": r.user_id, "concept_id": r.concept_id, "timestamp": r.timestamp,
                        "correct": int(r.correct), "response_time": r.response_time} for r in rows])
    assert df["timestamp"].iloc[0] == datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    train = training_rows(df)  # straight into the Phase 4 retraining format
    assert list(train["history_seen"]) == [1, 2] and list(train["correct"]) == [0, 1]


def test_api_works_without_trained_models(tmp_path, ids):
    empty = tmp_path / "no-models"
    empty.mkdir()
    with TestClient(create_app(Settings(database_url=_url(tmp_path), models_dir=empty))) as c:
        assert "built-in default" in c.get("/health").json()["models"]["forgetting"]
        body = log(c, ids("u"), ids("c"), True, T0)
        assert 0 < body["p_recall_now"] <= 1


def test_interactive_docs_and_openapi_schema_render(client):
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = set(schema.json()["paths"])
    assert {"/log_answer", "/predict_recall", "/next_reviews", "/mastery", "/weak_spots", "/health"} <= paths
    assert client.get("/docs").status_code == 200
