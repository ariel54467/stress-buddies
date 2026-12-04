"""Accounts (Phase 3, M10): sign up / in / out, tokens, the app-wide guard on EVERY endpoint, invite codes,
login throttling and deleting an account with all its data. SQLite or TEST_DATABASE_URL."""

import os
import uuid

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from api.auth import check_password, hash_password
from api.main import create_app
from api.settings import Settings
from stressbuddies.notes.sample_lectures import build_deck_pdf
from stressbuddies.paths import MODELS

PUBLIC = {"/health", "/auth/signup", "/auth/login"}


def make_client(tmp_path, **kw):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    settings = Settings(database_url=url, models_dir=MODELS, mood_text_model="lexicon", notes_embedder="hashing",
                        llm_mode="offline", **kw)
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, auth_required=True) as c:
        yield c


def name():
    return f"u{uuid.uuid4().hex[:10]}"


def signup(client, username=None, password="correct horse", **kw):
    username = username or name()
    r = client.post("/auth/signup", json={"username": username, "password": password, "name": "Ryl", **kw})
    assert r.status_code == 201, r.text
    body = r.json()
    return body["user_id"], {"Authorization": f"Bearer {body['token']}"}


def test_password_hashing():
    h = hash_password("correct horse")
    assert h.startswith("scrypt$") and "correct" not in h
    assert check_password("correct horse", h) and not check_password("correct hors", h)
    assert hash_password("same") != hash_password("same")  # salted
    assert not check_password("x", "garbage")


def test_signup_login_logout(client):
    uname = name().upper()  # usernames are case-insensitive
    uid, auth = signup(client, uname)
    assert uid == uname.lower()
    assert client.get("/auth/me", headers=auth).json() == {**client.get("/auth/me", headers=auth).json(),
                                                           "user_id": uid, "name": "Ryl"}
    assert client.post("/auth/login", json={"username": uid, "password": "wrong pass"}).status_code == 401
    again = client.post("/auth/login", json={"username": uname, "password": "correct horse"})
    assert again.status_code == 200 and again.json()["token"] != auth["Authorization"][7:]
    assert client.post("/auth/logout", headers=auth).status_code == 204
    r = client.get("/auth/me", headers=auth)
    assert r.status_code == 401 and "expired" in r.json()["detail"]
    other = {"Authorization": f"Bearer {again.json()['token']}"}  # the other device stays signed in
    assert client.get("/auth/me", headers=other).status_code == 200


def test_signup_rules(client):
    uid, _ = signup(client)
    assert client.post("/auth/signup", json={"username": uid, "password": "another one"}).status_code == 409
    assert client.post("/auth/signup", json={"username": "a b c", "password": "12345678"}).status_code == 422
    assert client.post("/auth/signup", json={"username": name(), "password": "short"}).status_code == 422


def test_invite_code(tmp_path):
    with make_client(tmp_path, auth_required=True, signup_code="nthu-ee") as c:
        assert c.get("/health").json()["auth"] == {"required": True, "invite_code": True}
        r = c.post("/auth/signup", json={"username": name(), "password": "12345678"})
        assert r.status_code == 403 and "invite code" in r.json()["detail"]
        assert c.post("/auth/signup", json={"username": name(), "password": "12345678",
                                            "invite_code": "nthu-ee"}).status_code == 201


def test_guard_when_auth_is_required(client, tmp_path):
    uid, auth = signup(client)
    assert client.get("/health").status_code == 200  # public
    assert client.get("/mastery", params={"user_id": uid}).status_code == 401  # no token
    assert client.get("/mastery", params={"user_id": uid}, headers=auth).status_code == 200
    bad = {"Authorization": "Bearer not-a-real-token"}
    assert client.get("/mastery", params={"user_id": uid}, headers=bad).status_code == 401
    victim = name()
    assert client.get("/mastery", params={"user_id": victim}, headers=auth).status_code == 403
    assert client.post("/log_answer", headers=auth, json={"user_id": victim, "concept_id": "c",
                                                          "correct": True}).status_code == 403
    # smuggling: own id in the query, someone else's in the body
    assert client.post(f"/chat?user_id={uid}", headers=auth,
                       json={"user_id": victim, "message": "hi"}).status_code == 403
    pdf = build_deck_pdf("opamp", tmp_path / "o.pdf").read_bytes()
    assert client.post("/documents", headers=auth, data={"user_id": victim},
                       files={"file": ("o.pdf", pdf, "application/pdf")}).status_code == 403
    assert client.post("/documents", headers=auth, data={"user_id": uid},
                       files={"file": ("o.pdf", pdf, "application/pdf")}).status_code == 201


def test_every_endpoint_refuses_another_users_data(client):
    """One check guards all routes: walk every API route and ask about someone else."""
    _uid, auth = signup(client)
    victim = name()
    checked = []
    for route in client.app.routes:
        if not isinstance(route, APIRoute) or route.path in PUBLIC or route.path.startswith("/auth/"):
            continue
        path = route.path.replace("{document_id}", "1")
        for method in route.methods:
            if method in ("GET", "DELETE"):
                r = client.request(method, path, params={"user_id": victim}, headers=auth)
            elif path == "/documents":
                r = client.request(method, path, data={"user_id": victim}, files={"file": ("a.pdf", b"%PDF")},
                                   headers=auth)
            else:
                r = client.request(method, path, json={"user_id": victim}, headers=auth)
            assert r.status_code == 403, (method, path, r.status_code, r.text[:200])
            checked.append(f"{method} {path}")
    assert len(checked) == 23, checked  # every data endpoint (update this when adding one)


def test_dev_mode_is_open_but_still_checks_tokens(tmp_path):
    with make_client(tmp_path) as c:  # AUTH_REQUIRED off: local dev and the other tests
        assert c.get("/health").json()["auth"]["required"] is False
        assert c.get("/mastery", params={"user_id": "anyone"}).status_code == 200
        _uid, auth = signup(c)
        assert c.get("/mastery", params={"user_id": "someone-else"}, headers=auth).status_code == 403
        assert c.get("/auth/me").status_code == 401


def test_login_throttle(client):
    uid, _ = signup(client)
    for _ in range(10):
        assert client.post("/auth/login", json={"username": uid, "password": "nope nope"}).status_code == 401
    r = client.post("/auth/login", json={"username": uid, "password": "correct horse"})
    assert r.status_code == 429


def test_delete_account_removes_everything(client, tmp_path):
    uid, auth = signup(client)
    client.put("/settings", headers=auth, json={"user_id": uid, "mood_tracking": True})
    client.post("/checkin", headers=auth, json={"user_id": uid, "energy": 3, "stress": 3})
    pdf = build_deck_pdf("opamp", tmp_path / "o.pdf").read_bytes()
    doc = client.post("/documents", headers=auth, data={"user_id": uid},
                      files={"file": ("o.pdf", pdf, "application/pdf")}).json()
    client.post(f"/documents/{doc['id']}/quiz", headers=auth, json={"user_id": uid})
    q = client.get("/quiz/next", params={"user_id": uid, "n": 1}, headers=auth).json()["items"][0]
    client.post("/quiz/answer", headers=auth, json={"user_id": uid, "question_id": q["question_id"], "choice": 0})
    rec = client.post("/coach", headers=auth, json={"user_id": uid}).json()["recommendation"]
    assert rec["kind"] == "study" and rec["log_id"]  # the coach's suggestion is logged (Phase 4c)
    r = client.delete("/auth/account", headers=auth)
    assert r.status_code == 200, r.text
    d = r.json()["deleted"]
    assert d["answers"] == 1 and d["quiz_attempts"] == 1 and d["mood_checkins"] == 1 and d["account"] == 1
    assert d["settings"] == 1 and d["tokens"] >= 1 and d["documents"] == 1 and d["documents_left"] == 0
    assert d["coach_log"] == 1
    assert client.get("/auth/me", headers=auth).status_code == 401
    assert client.post("/auth/login", json={"username": uid, "password": "correct horse"}).status_code == 401
    uid2, auth2 = signup(client, uid)  # the name is free again, and the new account starts empty
    assert client.get("/mastery", params={"user_id": uid2}, headers=auth2).json()["items"] == []
    assert client.get("/documents", params={"user_id": uid2}, headers=auth2).json()["items"] == []


@pytest.mark.parametrize("ctype", ["application/vnd.api+json", "application/json; charset=utf-8",
                                   "application/merge-patch+json", "text/plain", None])
def test_guard_reads_every_json_body_fastapi_would(client, ctype):
    """fix/m10-guard-json-bypass: FastAPI also parses `application/*+json` bodies as JSON; the guard only
    looked at `application/json`, so another user's id got through (201)."""
    _, auth = signup(client)
    headers = {**auth, **({"Content-Type": ctype} if ctype else {})}
    body = '{"user_id": "victim-user", "concept_id": "x", "correct": true}'
    r = client.post("/log_answer", content=body, headers=headers)
    assert r.status_code in (403, 422), (ctype, r.status_code, r.text)  # never accepted for the victim
    assert client.get("/mastery", params={"user_id": "victim-user"}, headers=auth).status_code == 403


def test_change_password_signs_out_other_devices(client):
    uid, auth = signup(client)
    other = client.post("/auth/login", json={"username": uid, "password": "correct horse"}).json()["token"]
    bad = client.put("/auth/password", headers=auth, json={"current": "nope nope", "new": "brand new pass"})
    assert bad.status_code == 403
    assert client.put("/auth/password", headers=auth,
                      json={"current": "correct horse", "new": "brand new pass"}).status_code == 204
    assert client.get("/auth/me", headers=auth).status_code == 200  # this device stays signed in
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {other}"}).status_code == 401
    assert client.post("/auth/login", json={"username": uid, "password": "correct horse"}).status_code == 401
    assert client.post("/auth/login", json={"username": uid, "password": "brand new pass"}).status_code == 200


def test_feedback(client):
    uid, auth = signup(client)
    r = client.post("/feedback", headers=auth, json={"user_id": uid, "helpful": 4, "annoying": 2,
                                                     "tone": "just_right", "comment": " nice nudges ", "lang": "en"})
    assert r.status_code == 201 and r.json()["user_id"] == uid
    assert client.post("/feedback", headers=auth, json={"user_id": uid}).status_code == 422  # empty
    assert client.post("/feedback", headers=auth, json={"user_id": uid, "tone": "rude"}).status_code == 422
    assert client.post("/feedback", headers=auth, json={"user_id": uid, "helpful": 9}).status_code == 422
    assert client.post("/feedback", headers=auth, json={"user_id": "someone", "helpful": 3}).status_code == 403
    assert client.delete("/auth/account", headers=auth).json()["deleted"]["feedback"] == 1
