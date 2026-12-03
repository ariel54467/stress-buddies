"""API tests for the buddy (Phase 3, M9): POST /buddy/home, the quiz reaction, the chat language setting,
and the check-in privacy rule (stored only with mood tracking on). Fast settings, SQLite or TEST_DATABASE_URL."""

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from stressbuddies.notes.sample_lectures import build_deck_pdf
from stressbuddies.notes.text import cjk_count
from stressbuddies.paths import MODELS

NOON_TAIPEI = datetime(2026, 12, 4, 4, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def opamp_pdf(tmp_path_factory):
    return build_deck_pdf("opamp", tmp_path_factory.mktemp("pdf") / "opamp.pdf").read_bytes()


@pytest.fixture
def client(tmp_path):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    settings = Settings(database_url=url, models_dir=MODELS, mood_text_model="lexicon", notes_embedder="hashing",
                        llm_mode="offline")
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def user():
    return f"student-{uuid.uuid4().hex[:8]}"


def home(client, user, **kw):
    r = client.post("/buddy/home", json={"user_id": user, "name": "Ryl", "at": NOON_TAIPEI.isoformat(), **kw})
    assert r.status_code == 200, r.text
    return r.json()


def with_quiz(client, user, pdf):
    doc = client.post("/documents", data={"user_id": user}, files={"file": ("o.pdf", pdf, "application/pdf")}).json()
    client.post(f"/documents/{doc['id']}/quiz", json={"user_id": user})
    return client.get("/concepts", params={"user_id": user}).json()["items"]


def test_new_user_gets_a_greeting_and_a_plan(client, user):
    b = home(client, user)
    assert b["greeting"] == "Hey Ryl 👋" or "Ryl" in b["greeting"]
    assert b["lang"] == "en" and b["headline"].startswith("No answers this week")
    assert b["plan"]["rule"] == 11 and b["plan"]["session"]["kind"] == "full"
    assert b["nudges"] == [] and b["wins"] == [] and b["streak_days"] == 0
    assert b["checkin"]["prompt"] == "How's your brain today?" and b["checkin"]["done_today"] is None


def test_history_gives_nudges_and_wins_in_every_language(client, user, opamp_pdf):
    concepts = with_quiz(client, user, opamp_pdf)
    for i, c in enumerate(concepts[:4]):  # studied last week; the first concept 4/4 right, the others 0111
        for k in range(4):
            when = NOON_TAIPEI - timedelta(days=8 - 2 * k, hours=i)
            client.post("/log_answer", json={"user_id": user, "concept_id": c["concept_id"],
                                             "correct": k != 0 or i == 0, "timestamp": when.isoformat()})
    en = home(client, user, lang="en")
    assert en["nudges"], "studied a week ago -> something is fading"
    n = en["nudges"][0]
    assert n["name"] in {c["name"] for c in concepts} and n["name"] in n["message"]
    assert n["why"].endswith(f"by {n['by_label']}") and 0 <= n["p_forget_by"] <= 1
    assert any(w["kind"] in ("streak", "mastered", "remembered") for w in en["wins"])
    for lang in ("zh", "mixed"):
        b = home(client, user, lang=lang)
        assert b["lang"] == lang and cjk_count(b["greeting"] + b["headline"] + b["nudges"][0]["why"]) > 5
        assert b["plan"]["message"] != en["plan"]["message"]


def test_checkin_without_tracking_shapes_the_plan_but_is_not_stored(client, user):
    b = home(client, user, energy=1, stress=2)
    assert b["checkin"]["stored"] is False and "🪫" in b["checkin"]["reply"]
    assert b["inputs"]["mood"] == "tired" and b["plan"]["session"] == {
        "kind": "quick", "minutes": 5, "questions": 3, "label": "⚡ 5-min quick review · 3 questions"}
    assert client.get("/mood", params={"user_id": user}).json()["tracking"] is False
    assert home(client, user)["inputs"]["mood"] == "okay"  # nothing was remembered


def test_checkin_with_tracking_is_stored(client, user):
    client.put("/settings", json={"user_id": user, "mood_tracking": True})
    assert home(client, user)["checkin"]["done_today"] is False
    b = home(client, user, energy=5, stress=1)
    assert b["checkin"]["stored"] is True and b["inputs"]["mood"] == "motivated"
    assert home(client, user)["checkin"]["done_today"] is True
    assert client.delete("/mood", params={"user_id": user}).json()["checkins_deleted"] == 1


def test_quiz_answer_comes_with_a_reaction(client, user, opamp_pdf):
    concepts = with_quiz(client, user, opamp_pdf)
    target = next(c for c in concepts if c["n_questions"] >= 1)["concept_id"]
    t0 = NOON_TAIPEI - timedelta(days=1)
    for k in range(2):
        client.post("/log_answer", json={"user_id": user, "concept_id": target, "correct": True,
                                         "timestamp": (t0 + timedelta(minutes=k)).isoformat()})
    q = client.get("/quiz/next", params={"user_id": user, "n": 1, "concept_id": target}).json()["items"][0]
    first = client.post("/quiz/answer", json={"user_id": user, "question_id": q["question_id"], "choice": 0,
                                              "answer": "x"}).json()
    assert first["buddy"]["message"]
    if first["correct"]:  # third right in a row on this concept
        assert first["buddy"]["kind"] in ("streak", "mastered")
    else:
        assert first["buddy"]["kind"] == "wrong"
    zh = client.post("/quiz/answer", json={"user_id": user, "question_id": q["question_id"], "choice": 0,
                                           "answer": "x", "lang": "zh"}).json()
    assert cjk_count(zh["buddy"]["message"]) > 0


def test_chat_language_setting(client, user, opamp_pdf):
    with_quiz(client, user, opamp_pdf)
    auto = client.post("/chat", json={"user_id": user, "message": "What is slew rate?"}).json()
    forced = client.post("/chat", json={"user_id": user, "message": "What is slew rate?", "lang": "zh"}).json()
    mixed = client.post("/chat", json={"user_id": user, "message": "slew rate 是什麼意思？"}).json()
    assert auto["language"] == "en" and auto["answer"].startswith("Straight from your notes")
    assert forced["language"] == "zh" and forced["answer"].startswith("直接從你的筆記")
    assert mixed["language"] == "mixed" and "notes" in mixed["answer"].split("\n")[0]
    assert client.post("/chat", json={"user_id": user, "message": "hi", "lang": "fr"}).status_code == 422


def test_plan_and_checkin_follow_the_language(client, user):
    """fix/m9-language-leaks: the coach's reasons / chips and a stored check-in reply were English-only."""
    client.put("/settings", json={"user_id": user, "mood_tracking": True})
    home(client, user, lang="en", energy=2, stress=2)  # stored
    zh = home(client, user, lang="zh")  # no energy sent: the stored check-in is said again, in 中文
    assert zh["checkin"]["done_today"] is True and cjk_count(zh["checkin"]["reply"]) > 3
    assert all(cjk_count(r) > 0 for r in zh["plan"]["reasons"])
    assert zh["plan"]["then"] is None or cjk_count(zh["plan"]["then"]) > 0
    assert zh["plan"]["method_name"] is None or cjk_count(zh["plan"]["method_name"]) > 0
