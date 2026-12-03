"""API tests for Phase 1b: mood (opt-in, delete), progress and the coach. Uses the keyword text model
so tests stay fast; tests/test_mood_model.py covers the trained transformer."""

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from api.db import MoodCheckin, MoodSignal
from api.main import create_app
from api.settings import Settings
from stressbuddies.paths import MODELS

T0 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)  # 15:00 in Taipei


@pytest.fixture
def client(tmp_path):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    with TestClient(create_app(Settings(database_url=url, models_dir=MODELS, mood_text_model="lexicon"))) as c:
        yield c


@pytest.fixture
def user():
    return f"student-{uuid.uuid4().hex[:8]}"


def opt_in(client, user, **extra):
    r = client.put("/settings", json={"user_id": user, "mood_tracking": True, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def answer(client, user, concept, correct, when):
    r = client.post("/log_answer", json={"user_id": user, "concept_id": concept, "correct": correct,
                                         "response_time": 8.0, "timestamp": when.isoformat()})
    assert r.status_code == 201, r.text


def test_mood_tracking_is_opt_in(client, user):
    r = client.post("/checkin", json={"user_id": user, "energy": 2, "stress": 2})
    assert r.status_code == 403 and "Opt in" in r.json()["detail"]
    assert client.get("/mood", params={"user_id": user}).json()["tracking"] is False
    assert client.get("/settings", params={"user_id": user}).json()["mood_tracking"] is False
    assert opt_in(client, user)["mood_tracking"] is True
    r = client.post("/checkin", json={"user_id": user, "energy": 2, "stress": 2, "timestamp": T0.isoformat()})
    assert r.status_code == 201 and r.json()["state"] == "tired"
    mood = client.get("/mood", params={"user_id": user, "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert mood["tracking"] and mood["reading"]["state"] == "tired" and mood["reading"]["source"] == "checkin"


def test_chat_text_is_never_stored_and_distress_is_always_checked(client, user):
    r = client.post("/mood/text", json={"user_id": user, "text": "this exam, I want to die"}).json()
    assert r["distress"] and r["support"]["stop_study_tips"] and r["support"]["contacts"]
    assert r["stored"] is False  # not opted in: nothing stored, but the guardrail still ran
    opt_in(client, user)
    r = client.post("/mood/text", json={"user_id": user, "text": "so tired, stayed up till 4"}).json()
    assert r["stored"] and r["state"] == "tired" and r["support"] is None
    assert "text" not in MoodSignal.__table__.columns  # by design there is nowhere to store the message
    with client.app.state.brain.db.Session() as s:
        assert s.scalar(select(func.count()).select_from(MoodSignal).where(MoodSignal.user_id == user)) == 1


def test_delete_mood_removes_everything_and_switches_tracking_off(client, user):
    opt_in(client, user)
    client.post("/checkin", json={"user_id": user, "energy": 4, "stress": 2})
    client.post("/mood/text", json={"user_id": user, "text": "let's go, finally get it"})
    r = client.delete("/mood", params={"user_id": user}).json()
    assert (r["checkins_deleted"], r["signals_deleted"], r["mood_tracking"]) == (1, 1, False)
    assert client.get("/mood", params={"user_id": user}).json()["tracking"] is False
    with client.app.state.brain.db.Session() as s:
        for table in (MoodCheckin, MoodSignal):
            assert s.scalar(select(func.count()).select_from(table).where(table.user_id == user)) == 0


def test_settings_validate_time_zone_and_input_ranges(client, user):
    assert client.put("/settings", json={"user_id": user, "timezone": "Mars/Olympus_Mons"}).status_code == 422
    assert client.put("/settings", json={"user_id": user, "timezone": "Asia/Taipei"}).status_code == 200
    opt_in(client, user)
    assert client.post("/checkin", json={"user_id": user, "energy": 6, "stress": 1}).status_code == 422


def test_progress_reports_week_streak_trend_and_score(client, user):
    for d in range(10):
        for i in range(6):
            answer(client, user, f"c{i % 2}", i % 3 != 0, T0 - timedelta(days=d) + timedelta(minutes=i))
    p = client.get("/progress", params={"user_id": user, "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    prog = p["progress"]
    assert prog["streak_days"] == 10 and prog["week"]["answers"] == 42
    assert prog["trend"]["label"] in {"improving", "declining", "steady", "plateau"} and 0 <= prog["score"] <= 100
    assert prog["headline"]


def test_coach_follows_mood_and_exam_date(client, user):
    opt_in(client, user)
    for i in range(8):
        answer(client, user, "laplace" if i % 2 else "kcl", i % 2 == 0, T0 - timedelta(hours=3) + timedelta(minutes=i))
    client.post("/checkin", json={"user_id": user, "energy": 3, "stress": 5, "timestamp": T0.isoformat()})
    body = client.post("/coach", json={"user_id": user, "days_until_exam": 2,
                                       "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    rec = body["recommendation"]
    assert (rec["method"], rec["minutes"]) == ("mock_exam", 15) and rec["focus"][0] == "laplace"
    assert body["inputs"]["mood"] == "stressed"
    # exam date saved in the settings is used when the request has none (local date in Taipei)
    opt_in(client, user, exam_date=(T0 + timedelta(days=2)).date().isoformat())
    body = client.post("/coach", json={"user_id": user, "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert body["inputs"]["days_until_exam"] == 2


def test_coach_switches_to_support_on_distress(client, user):
    answer(client, user, "laplace", False, T0)
    body = client.post("/coach", json={"user_id": user, "message": "我真的撐不下去了", "days_until_exam": 1}).json()
    rec = body["recommendation"]
    assert rec["kind"] == "support" and rec["method"] is None
    assert "1925" in rec["support"]["message"] and rec["support"]["contacts"]


def test_coach_works_without_mood_tracking(client, user):
    answer(client, user, "kcl", True, T0)
    body = client.post("/coach", json={"user_id": user, "at": (T0 + timedelta(hours=1)).isoformat()}).json()
    assert body["inputs"]["mood_tracking"] is False and body["inputs"]["mood"] == "okay"
    assert body["recommendation"]["kind"] in {"study", "break"}


def test_openapi_lists_the_phase1b_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/settings", "/checkin", "/mood/text", "/mood", "/progress", "/coach"} <= set(paths)
    assert "delete" in paths["/mood"] and client.get("/health").json()["models"]["mood_text"] == "lexicon"
