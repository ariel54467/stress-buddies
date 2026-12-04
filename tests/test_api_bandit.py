"""API tests for the bandit coach (Phase 4c): study suggestions are logged once per situation with their odds,
exploration swaps the method and says so (in every language), and the mood privacy rules hold for the log."""

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from api.db import CoachLog
from api.main import create_app
from api.settings import Settings
from stressbuddies.paths import MODELS

T0 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)  # 15:00 in Taipei


def make_client(tmp_path, **extra):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    settings = Settings(database_url=url, models_dir=MODELS, mood_text_model="lexicon", notes_embedder="hashing",
                        llm_mode="offline", coach_policy="rules", **extra)
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


@pytest.fixture
def explorer(tmp_path):
    with make_client(tmp_path, coach_explore=1.0) as c:
        yield c


@pytest.fixture
def user():
    return f"student-{uuid.uuid4().hex[:8]}"


def rows(client, user) -> list[CoachLog]:
    with client.app.state.brain.db.Session() as s:
        return s.scalars(select(CoachLog).where(CoachLog.user_id == user).order_by(CoachLog.id)).all()


def setup_stressed(client, user):
    client.put("/settings", json={"user_id": user, "mood_tracking": True})
    for i in range(6):
        when = T0 - timedelta(hours=3) + timedelta(minutes=i)
        client.post("/log_answer", json={"user_id": user, "concept_id": "laplace" if i % 2 else "kcl",
                                         "correct": i % 2 == 0, "timestamp": when.isoformat()})
    client.post("/checkin", json={"user_id": user, "energy": 3, "stress": 5, "timestamp": T0.isoformat()})


def coach(client, user, at, **kw):
    r = client.post("/coach", json={"user_id": user, "at": at.isoformat(), **kw})
    assert r.status_code == 200, r.text
    return r.json()["recommendation"]


def test_suggestions_are_logged_once_per_situation(client, user):
    setup_stressed(client, user)
    rec = coach(client, user, T0 + timedelta(hours=1), days_until_exam=2)
    assert (rec["rule"], rec["method"], rec["policy"], rec["rule_method"]) == (2, "mock_exam", "rules", "mock_exam")
    log = rows(client, user)
    assert len(log) == 1 and log[0].id == rec["log_id"] and log[0].propensity == 1.0
    assert log[0].context == {"mood": "stressed", "days_until_exam": 2.0, "trend": "not enough data",
                              "fading_concepts": log[0].context["fading_concepts"], "local_hour": 16}
    # reloading the screen within 2 hours: the same suggestion, no new row
    assert coach(client, user, T0 + timedelta(hours=2), days_until_exam=2)["log_id"] == rec["log_id"]
    assert len(rows(client, user)) == 1
    # a new situation (exam further away -> rule 3) or 2+ hours later -> a new suggestion
    assert coach(client, user, T0 + timedelta(hours=2, minutes=5), days_until_exam=10)["rule"] == 3
    coach(client, user, T0 + timedelta(hours=5), days_until_exam=10)
    assert [r.rule for r in rows(client, user)] == [2, 3, 3]
    assert client.get("/health").json()["models"]["coach"] == "rules"


def test_exploration_swaps_the_method_and_says_so(explorer):
    user = "explorer-1"  # the draws depend on (user, time): a fixed name keeps the test reproducible
    setup_stressed(explorer, user)
    explorer.put("/settings", json={"user_id": user, "exam_date": "2026-12-03"})  # /buddy/home reads it too
    assert explorer.get("/health").json()["models"]["coach"] == "rules + 100% exploration"
    for h in range(1, 30, 3):  # each new 3-hour slot is a new draw; 4 in 5 land on another method
        rec = coach(explorer, user, T0 + timedelta(hours=h))
        if rec["method"] != rec["rule_method"]:
            break
    assert rec["policy"] == "explore" and rec["rule_method"] == "mock_exam"
    assert rec["minutes"] == {2: 15, 8: 45}[rec["rule"]]  # the situation's session length is kept
    assert rec["message"].startswith("Let's try something different today")
    assert rec["reasons"][-1] == "trying a different method, to learn what works for you"
    row = next(r for r in rows(explorer, user) if r.id == rec["log_id"])
    assert (row.method, row.rule_method, row.policy, row.propensity) == (rec["method"], "mock_exam", "explore", 0.2)
    # the buddy says it in the user's language (same situation within 2 hours -> the same suggestion)
    at = T0 + timedelta(hours=h, minutes=30)
    plan = explorer.post("/buddy/home", json={"user_id": user, "lang": "zh", "at": at.isoformat()}).json()["plan"]
    assert plan["log_id"] == rec["log_id"] and plan["method"] == rec["method"]
    assert plan["message"].startswith("今天換個方法試試看") and plan["reasons"][-1] == "試試不同的方法，看哪種最適合你"
    assert plan["method_name"] and "(" not in plan["method_name"]  # 中文 name, not coach.py's English


def test_support_and_sleep_are_never_explored_or_logged(explorer, user):
    explorer.post("/log_answer", json={"user_id": user, "concept_id": "kcl", "correct": False})
    rec = explorer.post("/coach", json={"user_id": user, "message": "I want to die"}).json()["recommendation"]
    assert rec["kind"] == "support" and rec["policy"] == "rules" and rec["log_id"] is None
    explorer.put("/settings", json={"user_id": user, "mood_tracking": True})
    late = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)  # 02:00 in Taipei
    explorer.post("/checkin", json={"user_id": user, "energy": 1, "stress": 2, "timestamp": late.isoformat()})
    assert coach(explorer, user, late + timedelta(minutes=5))["rule"] == 1
    assert rows(explorer, user) == []


def test_a_past_exam_is_no_exam(client, user):
    """Bug found re-checking 4c: 11 days after a saved exam date the coach still said "Exam mode 🔥 ... exam
    today" (rule 8), and the bandit's log recorded an exam within 3 days."""
    client.post("/log_answer", json={"user_id": user, "concept_id": "kcl", "correct": True,
                                     "timestamp": T0.isoformat()})
    client.put("/settings", json={"user_id": user, "exam_date": "2026-11-20"})
    body = client.post("/coach", json={"user_id": user, "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert body["inputs"]["days_until_exam"] is None and body["recommendation"]["rule"] != 8
    assert rows(client, user)[0].context["days_until_exam"] is None
    home = client.post("/buddy/home", json={"user_id": user, "lang": "en",
                                            "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert "Exam mode" not in home["plan"]["message"] and home["exam"]["days"] is None
    # the exam day itself still counts
    client.put("/settings", json={"user_id": user, "exam_date": "2026-12-01"})
    body = client.post("/coach", json={"user_id": user, "at": (T0 + timedelta(hours=4)).isoformat()}).json()
    assert body["inputs"]["days_until_exam"] == 0 and body["recommendation"]["rule"] == 8


def test_empty_explore_setting_means_off(monkeypatch):
    monkeypatch.setenv("COACH_EXPLORE", "")  # "COACH_EXPLORE=" in .env: the launcher reads it as 0, so must the API
    assert Settings().coach_explore == 0.0


def test_mood_privacy_holds_for_the_log(client, user):
    client.post("/log_answer", json={"user_id": user, "concept_id": "kcl", "correct": True,
                                     "timestamp": T0.isoformat()})
    # not opted in + a one-tap check-in: it shapes the plan, but nothing about it is kept
    home = client.post("/buddy/home", json={"user_id": user, "energy": 1, "stress": 5,
                                            "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert home["inputs"]["mood"] != "okay" and rows(client, user) == []
    # not opted in, no check-in: logged, without a mood
    coach(client, user, T0 + timedelta(hours=1))
    assert [r.context["mood"] for r in rows(client, user)] == [None]
    # opted in: logged with the mood; DELETE /mood deletes the log too
    client.put("/settings", json={"user_id": user, "mood_tracking": True})
    client.post("/checkin", json={"user_id": user, "energy": 5, "stress": 1,
                                  "timestamp": (T0 + timedelta(hours=4)).isoformat()})
    coach(client, user, T0 + timedelta(hours=4, minutes=1))
    assert [r.context["mood"] for r in rows(client, user)] == [None, "motivated"]
    r = client.delete("/mood", params={"user_id": user}).json()
    assert r["coach_log_deleted"] == 2 and rows(client, user) == []
