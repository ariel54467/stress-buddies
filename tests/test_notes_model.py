"""The served search model end to end (skipped if it isn't downloaded; scripts/eval_retrieval.py picks and
downloads it): a 中文 question finds the English slide, a mixed question finds the mixed slide, and a
question the notes don't cover is recognised as such."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from stressbuddies.notes.embed import is_downloaded
from stressbuddies.notes.sample_lectures import build_deck_pdf
from stressbuddies.paths import MODELS

CONFIG = MODELS / "notes_retrieval.json"
SERVED = json.loads(CONFIG.read_text(encoding="utf-8"))["embedder"] if CONFIG.exists() else None
pytestmark = pytest.mark.skipif(SERVED is None or not is_downloaded(SERVED),
                                reason="served search model not available (run scripts/eval_retrieval.py)")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("served")
    settings = Settings(database_url=f"sqlite:///{(d / 'test.db').as_posix()}", models_dir=MODELS,
                        mood_text_model="lexicon", notes_device="auto", llm_mode="offline")
    with TestClient(create_app(settings)) as c:
        user = f"student-{uuid.uuid4().hex[:8]}"
        for key in ("opamp", "laplace"):
            pdf = build_deck_pdf(key, d / f"{key}.pdf").read_bytes()
            r = c.post("/documents", data={"user_id": user}, files={"file": (f"{key}.pdf", pdf, "application/pdf")})
            assert r.status_code == 201, r.text
        c.user = user
        yield c


@pytest.mark.parametrize("question,title_part,page", [
    ("什麼是虛短路？", "Operational Amplifiers", 4),  # 中文 question, English slide
    ("right-sided signal 的 ROC 是哪一塊？", "Lecture 6", 5),  # mixed question, mixed slide
    ("When is a causal system stable?", "Lecture 6", 14),
])
def test_served_model_finds_the_slide_across_languages(client, question, title_part, page):
    body = client.post("/chat", json={"user_id": client.user, "message": question}).json()
    top = body["retrieved"][0]
    assert top["page"] == page and body["in_notes"] and body["citations"]
    assert title_part in body["citations"][0]["document_title"]


def test_offline_answer_quotes_a_content_page_not_the_summary(client):
    # a known ranking miss: the summary slide (p. 16) outranks the ROC slide (p. 5) for this wording;
    # the answer still quotes a content page, and the ROC slide is among the pages read
    body = client.post("/chat", json={"user_id": client.user, "message": "Laplace transform 的 ROC 是什麼？"}).json()
    assert 5 in [r["page"] for r in body["retrieved"]]
    assert all(c["page"] not in (2, 16) for c in body["citations"])


def test_served_model_knows_when_the_notes_do_not_cover_it(client):
    msg = "How does TCP congestion control work?"
    body = client.post("/chat", json={"user_id": client.user, "message": msg}).json()
    assert not body["in_notes"] and not body["citations"]


def test_health_names_the_served_model(client):
    assert client.get("/health").json()["models"]["notes_search"].startswith(SERVED)
