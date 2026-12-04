"""Phase 4 beta tools: the admin script (users / export / reset-password / delete-user) and the launcher's
safety checks. They run against the same database as the API."""

import csv
import uuid

from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from scripts import beta_admin, beta_server
from stressbuddies.paths import MODELS


def test_admin_export_is_pseudonymised_and_reset_password_works(tmp_path, capsys):
    url = f"sqlite:///{(tmp_path / 'beta.db').as_posix()}"
    settings = Settings(database_url=url, models_dir=MODELS, mood_text_model="lexicon", notes_embedder="hashing",
                        llm_mode="offline", auth_required=True)
    uid = f"ryl{uuid.uuid4().hex[:6]}"
    with TestClient(create_app(settings)) as c:
        tok = c.post("/auth/signup", json={"username": uid, "password": "correct horse"}).json()["token"]
        auth = {"Authorization": f"Bearer {tok}"}
        for ok in (True, False, True):
            c.post("/log_answer", headers=auth, json={"user_id": uid, "concept_id": "ee:op-amps", "correct": ok})
        c.post("/feedback", headers=auth, json={"user_id": uid, "helpful": 5, "comment": "nice"})
        rec = c.post("/coach", headers=auth, json={"user_id": uid}).json()["recommendation"]

        beta_admin.main(["--database-url", url, "users"])
        assert uid in capsys.readouterr().out
        beta_admin.main(["--database-url", url, "export", "--out", str(tmp_path / "out"), "--salt", "s"])
        rows = list(csv.DictReader(open(tmp_path / "out" / "answer_events.csv", encoding="utf-8")))
        assert len(rows) == 3 and {r["user_id"] for r in rows} == {beta_admin.pseudonym(uid, "s")}
        assert uid not in (tmp_path / "out" / "answer_events.csv").read_text(encoding="utf-8")
        assert [r["correct"] for r in rows] == ["1", "0", "1"] and rows[0]["concept_id"] == "ee:op-amps"
        fb = list(csv.DictReader(open(tmp_path / "out" / "feedback.csv", encoding="utf-8")))
        assert fb[0]["helpful"] == "5" and fb[0]["comment"] == "nice"
        # the coach's suggestion, ready for scripts/coach_bandit.py --beta (no mood: tracking is off)
        log = list(csv.DictReader(open(tmp_path / "out" / "coach_log.csv", encoding="utf-8")))
        assert len(log) == 1 and log[0]["user_id"] == beta_admin.pseudonym(uid, "s")
        assert log[0]["method"] == rec["method"] and log[0]["propensity"] == "1.0" and log[0]["mood"] == ""

        beta_admin.main(["--database-url", url, "reset-password", uid, "--password", "temporary pass"])
        assert c.get("/auth/me", headers=auth).status_code == 401  # signed out everywhere
        assert c.post("/auth/login", json={"username": uid, "password": "temporary pass"}).status_code == 200

        beta_admin.main(["--database-url", url, "delete-user", uid, "--yes"])
        assert c.post("/auth/login", json={"username": uid, "password": "temporary pass"}).status_code == 401


def test_launcher_refuses_an_unsafe_beta():
    problems, _ = beta_server.checks({}, open_signup=False, tunnel=False)
    assert any("SIGNUP_CODE" in p for p in problems)
    problems, warnings = beta_server.checks({"SIGNUP_CODE": "x"}, open_signup=False, tunnel=False)
    assert not [p for p in problems if "SIGNUP_CODE" in p]
    assert any("ANTHROPIC_API_KEY" in w for w in warnings)
    assert not [p for p in beta_server.checks({}, open_signup=True, tunnel=False)[0] if "SIGNUP_CODE" in p]
    # Phase 4c: no exploration = the beta can't teach the coach anything (a warning); nonsense = a problem
    assert any("COACH_EXPLORE is 0" in w for w in warnings)
    problems, warnings = beta_server.checks({"SIGNUP_CODE": "x", "COACH_EXPLORE": "0.2"}, False, False)
    assert not [m for m in problems + warnings if "COACH_EXPLORE" in m]
    for bad in ("20%", "1.5"):
        assert any("COACH_EXPLORE" in p for p in beta_server.checks({"COACH_EXPLORE": bad}, False, False)[0])


def test_env_file_parser(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nSIGNUP_CODE = 'nthu-ee'\nAUTH_REQUIRED=true\n#OFF=1\n", encoding="utf-8")
    assert beta_server.read_env_file(f) == {"SIGNUP_CODE": "nthu-ee", "AUTH_REQUIRED": "true"}


def test_env_file_inline_comments(tmp_path):
    """fix/p4a-launcher: `KEY=value  # note` kept "# note" as part of the value."""
    f = tmp_path / ".env"
    f.write_text("SIGNUP_CODE=nthu-ee   # for the EE class\nURL=https://x.org/#frag\nQ='a # b'\n", encoding="utf-8")
    assert beta_server.read_env_file(f) == {"SIGNUP_CODE": "nthu-ee", "URL": "https://x.org/#frag", "Q": "a # b"}


def test_app_is_rebuilt_when_its_config_changes(tmp_path, monkeypatch):
    """fix/p4a-launcher: only app/src was compared with the build, so a changed next.config.ts (e.g. the
    upload size fix) kept serving the old build."""
    import os
    import time

    app = tmp_path / "app"
    (app / "src").mkdir(parents=True)
    (app / ".next").mkdir()
    (app / "src" / "page.tsx").write_text("x")
    (app / "next.config.ts").write_text("x")
    (app / ".next" / "BUILD_ID").write_text("1")
    old = time.time() - 100
    os.utime(app / "src" / "page.tsx", (old, old))
    os.utime(app / ".next" / "BUILD_ID", (old + 10, old + 10))
    monkeypatch.setattr(beta_server, "APP", app)
    assert beta_server.needs_build() is True  # next.config.ts is newer than the build
    os.utime(app / "next.config.ts", (old, old))
    assert beta_server.needs_build() is False
