"""Run the class beta (Phase 4): look at who uses it, export the data for retraining, help someone who forgot
their password, delete an account. Works on the same database as the API (DATABASE_URL, default SQLite).

    uv run python scripts/beta_admin.py users
    uv run python scripts/beta_admin.py export --out data/beta            # pseudonymised CSVs
    uv run python scripts/beta_admin.py reset-password ryl               # prints a new temporary password
    uv run python scripts/beta_admin.py delete-user ryl --yes

Exports never contain usernames, passwords, chat text (the server never stores it) or PDF text. User ids are
replaced by a salted hash (the salt is printed once and NOT saved in the export), so the files can be shared
with a supervisor without saying who answered what.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import secrets
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # `api` is a top-level package of this repo

from sqlalchemy import func, select  # noqa: E402

from api.auth import Accounts, hash_password  # noqa: E402
from api.db import AnswerEvent, AuthToken, CoachLog, Database, Document, Feedback, MoodCheckin, User  # noqa: E402
from api.notes_service import NotesService  # noqa: E402
from api.services import StudyBrain  # noqa: E402
from api.settings import Settings  # noqa: E402


def pseudonym(user_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()[:12]


def cmd_users(db: Database, _args) -> None:
    with db.Session() as s:
        users = s.scalars(select(User).order_by(User.created_at)).all()
        answers = dict(s.execute(select(AnswerEvent.user_id, func.count()).group_by(AnswerEvent.user_id)).all())
        last = dict(s.execute(select(AnswerEvent.user_id, func.max(AnswerEvent.timestamp))
                              .group_by(AnswerEvent.user_id)).all())
        docs = dict(s.execute(select(Document.user_id, func.count()).group_by(Document.user_id)).all())
        fb = dict(s.execute(select(Feedback.user_id, func.count()).group_by(Feedback.user_id)).all())
    print(f"{'user':20} {'joined':10} {'answers':>7} {'PDFs':>4} {'feedback':>8}  last answer")
    for u in users:
        seen = f"{last[u.user_id]:%Y-%m-%d %H:%M}" if u.user_id in last else "-"
        print(f"{u.user_id:20} {u.created_at:%Y-%m-%d} {answers.get(u.user_id, 0):7d} {docs.get(u.user_id, 0):4d} "
              f"{fb.get(u.user_id, 0):8d}  {seen}")
    print(f"\n{len(users)} accounts, {sum(answers.values())} answers in total")


def cmd_export(db: Database, args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    salt = args.salt or secrets.token_hex(8)
    with db.Session() as s:
        events = s.execute(select(AnswerEvent.user_id, AnswerEvent.concept_id, AnswerEvent.timestamp,
                                  AnswerEvent.correct, AnswerEvent.response_time, AnswerEvent.source)
                           .order_by(AnswerEvent.timestamp, AnswerEvent.id)).all()
        feedback = s.execute(select(Feedback.user_id, Feedback.timestamp, Feedback.helpful, Feedback.annoying,
                                    Feedback.tone, Feedback.comment, Feedback.lang).order_by(Feedback.timestamp)).all()
        checkins = s.execute(select(MoodCheckin.user_id, MoodCheckin.timestamp, MoodCheckin.energy,
                                    MoodCheckin.stress).order_by(MoodCheckin.timestamp)).all()
        coach = s.execute(select(CoachLog.user_id, CoachLog.timestamp, CoachLog.rule, CoachLog.rule_method,
                                 CoachLog.method, CoachLog.propensity, CoachLog.policy, CoachLog.context)
                          .order_by(CoachLog.timestamp, CoachLog.id)).all()
    # the answer log in the public datasets' format: plugs straight into retraining (scripts/retrain_own_data.py)
    with open(out / "answer_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "concept_id", "timestamp", "correct", "response_time", "source"])
        for u, c, t, ok, rt, src in events:
            w.writerow([pseudonym(u, salt), c, t.isoformat(), int(ok), "" if rt is None else rt, src])
    with open(out / "feedback.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "helpful", "annoying", "tone", "comment", "lang"])
        for u, t, h, a, tone, comment, lang in feedback:
            w.writerow([pseudonym(u, salt), t.isoformat(), h, a, tone, comment, lang])
    with open(out / "checkins.csv", "w", newline="", encoding="utf-8") as f:  # opted-in users only, by design
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "energy", "stress"])
        for u, t, e, st in checkins:
            w.writerow([pseudonym(u, salt), t.isoformat(), e, st])
    # the coach's study suggestions, for the bandit (scripts/coach_bandit.py --beta <out>)
    ctx_keys = ("mood", "days_until_exam", "trend", "fading_concepts", "local_hour")
    with open(out / "coach_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "rule", "rule_method", "method", "propensity", "policy", *ctx_keys])
        for u, t, rule, rule_method, method, prop, policy, ctx in coach:
            w.writerow([pseudonym(u, salt), t.isoformat(), rule, rule_method, method, prop, policy,
                        *("" if ctx.get(k) is None else ctx[k] for k in ctx_keys)])
    users = Counter(u for u, *_ in events)
    print(f"wrote {out}/answer_events.csv ({len(events)} answers, {len(users)} users), feedback.csv "
          f"({len(feedback)}), checkins.csv ({len(checkins)}), coach_log.csv ({len(coach)})")
    print(f"pseudonym salt (keep it private, don't commit it): {salt}")


def cmd_reset_password(db: Database, args) -> None:
    new = args.password or secrets.token_urlsafe(9)
    with db.Session.begin() as s:
        user = s.get(User, args.username.lower())
        if user is None:
            raise SystemExit(f"no account {args.username!r}")
        user.password_hash = hash_password(new)
        n = s.query(AuthToken).filter(AuthToken.user_id == user.user_id).delete()  # sign out everywhere
    print(f"temporary password for {user.user_id}: {new}   ({n} device(s) signed out). "
          "They can change it in the app: Me -> Change password.")


def cmd_delete_user(db: Database, args) -> None:
    if not args.yes:
        raise SystemExit("this deletes everything about the user; add --yes to confirm")
    settings = Settings()
    notes = NotesService(db, settings.models_dir, StudyBrain(db, settings.models_dir), settings)
    counts = Accounts(db).delete_account(args.username.lower(), notes)
    print(f"deleted {args.username.lower()}: {counts}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database-url", default=None, help="default: DATABASE_URL / the API's default")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("users", help="accounts, answers, PDFs, feedback, last activity")
    ex = sub.add_parser("export", help="pseudonymised CSVs for retraining and the feedback report")
    ex.add_argument("--out", default=str(ROOT / "data" / "beta"))
    ex.add_argument("--salt", default=None, help="reuse a salt to keep pseudonyms stable across exports")
    rp = sub.add_parser("reset-password", help="set a new password and sign the user out everywhere")
    rp.add_argument("username")
    rp.add_argument("--password", default=None, help="default: a random one, printed")
    du = sub.add_parser("delete-user", help="delete an account and everything stored about it")
    du.add_argument("username")
    du.add_argument("--yes", action="store_true")
    args = ap.parse_args(argv)
    db = Database(args.database_url or Settings().database_url)
    {"users": cmd_users, "export": cmd_export, "reset-password": cmd_reset_password,
     "delete-user": cmd_delete_user}[args.cmd](db, args)


if __name__ == "__main__":
    main()
