"""Accounts for the class beta (Phase 3, M10): a username + password, and a sign-in token per device.

- Passwords: scrypt from Python's standard library (n=2**14, r=8, p=1, 16-byte random salt), compared in
  constant time. Never stored or logged in plain text.
- Tokens: 32 random bytes, sent as `Authorization: Bearer <token>`. Only their SHA-256 is stored, so a
  leaked database doesn't let anyone sign in. They expire after TOKEN_DAYS (30).
- Every request that names a `user_id` (query string, JSON body or form) must name the signed-in user:
  403 otherwise. One app-wide check (guard) covers every endpoint, including future ones.
- AUTH_REQUIRED=true (the beta): requests without a token get 401. Default false (local dev, tests): a token
  is checked if sent, but not required.
- SIGNUP_CODE: if set, signing up needs it (the beta is for one class).
- Login: after 10 wrong passwords for one username within 15 minutes, 429 until the window passes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import delete, select

from api.db import (
    AnswerEvent,
    AuthToken,
    CoachLog,
    Database,
    Document,
    Feedback,
    MoodCheckin,
    MoodSignal,
    QuizAttempt,
    User,
    UserSettings,
)
from api.services import utcnow

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,31}$")
MIN_PASSWORD = 8
SCRYPT = {"n": 2**14, "r": 8, "p": 1}
MAX_FAILS, FAIL_WINDOW_S = 10, 15 * 60
# paths anyone may call; /auth/me, /auth/logout and DELETE /auth/account need a token themselves
PUBLIC = {"/health", "/auth/signup", "/auth/login"}


def hash_password(password: str, salt: bytes | None = None, n: int = SCRYPT["n"], r: int = SCRYPT["r"],
                  p: int = SCRYPT["p"]) -> str:
    salt = salt or secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")  # noqa: E731
    return f"scrypt${n}${r}${p}${b64(salt)}${b64(key)}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, key = stored.split("$")
        pad = lambda s: base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))  # noqa: E731
        again = hashlib.scrypt(password.encode("utf-8"), salt=pad(salt), n=int(n), r=int(r), p=int(p),
                               dklen=len(pad(key)))
        return hmac.compare_digest(again, pad(key))
    except (ValueError, TypeError):
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthError(HTTPException):
    def __init__(self, status: int, detail: str):
        super().__init__(status, detail, headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


class Accounts:
    def __init__(self, db: Database, signup_code: str = "", token_days: float = 30.0):
        self.db, self.signup_code, self.token_days = db, signup_code, token_days
        self._fails: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    # ----- sign up / in / out -------------------------------------------------------------------
    def _issue(self, user_id: str) -> tuple[str, datetime]:
        token = secrets.token_urlsafe(32)
        now = utcnow()
        expires = now + timedelta(days=self.token_days)
        with self.db.Session.begin() as s:
            s.add(AuthToken(token_hash=token_hash(token), user_id=user_id, created_at=now, expires_at=expires))
        return token, expires

    def signup(self, username: str, password: str, name: str, invite_code: str | None) -> tuple[User, str, datetime]:
        if self.signup_code and not hmac.compare_digest((invite_code or "").strip(), self.signup_code):
            raise AuthError(403, "invite code needed: ask whoever runs this Stress Buddies")
        user_id = username.strip().lower()
        if not USERNAME_RE.match(user_id):
            raise AuthError(422, "username: 3-32 letters, digits, - or _ (starting with a letter or digit)")
        if len(password) < MIN_PASSWORD:
            raise AuthError(422, f"password: at least {MIN_PASSWORD} characters")
        user = User(user_id=user_id, name=(name or user_id).strip()[:64], password_hash=hash_password(password),
                    created_at=utcnow())
        with self.db.Session.begin() as s:
            if s.get(User, user_id) is not None:
                raise AuthError(409, "that username is taken")
            s.add(user)
        token, expires = self._issue(user_id)
        return user, token, expires

    def login(self, username: str, password: str) -> tuple[User, str, datetime]:
        user_id = username.strip().lower()
        now = time.monotonic()
        with self._lock:
            if len(self._fails) > 10_000:  # forget stale entries (random usernames can't grow this forever)
                for k in [k for k, q in self._fails.items() if not q or now - q[-1] > FAIL_WINDOW_S]:
                    del self._fails[k]
            fails = self._fails[user_id]
            while fails and now - fails[0] > FAIL_WINDOW_S:
                fails.popleft()
            if len(fails) >= MAX_FAILS:
                raise AuthError(429, "too many wrong passwords: try again in 15 minutes")
        with self.db.Session() as s:
            user = s.get(User, user_id)
        # check a dummy hash for unknown users too, so the answer time doesn't reveal who has an account
        ok = check_password(password, user.password_hash if user else _DUMMY)
        if user is None or not ok:
            with self._lock:
                self._fails[user_id].append(now)
            raise AuthError(401, "wrong username or password")
        with self._lock:
            self._fails.pop(user_id, None)
        token, expires = self._issue(user_id)
        return user, token, expires

    def change_password(self, user_id: str, old: str, new: str, keep_token: str | None) -> None:
        """Needs the current password; signs out every other device."""
        with self.db.Session.begin() as s:
            user = s.get(User, user_id)
            if user is None or not check_password(old, user.password_hash):
                raise AuthError(403, "the current password is wrong")
            if len(new) < MIN_PASSWORD:
                raise AuthError(422, f"password: at least {MIN_PASSWORD} characters")
            user.password_hash = hash_password(new)
            others = delete(AuthToken).where(AuthToken.user_id == user_id)
            if keep_token:
                others = others.where(AuthToken.token_hash != token_hash(keep_token))
            s.execute(others)

    def logout(self, token: str) -> None:
        with self.db.Session.begin() as s:
            s.execute(delete(AuthToken).where(AuthToken.token_hash == token_hash(token)))

    def user_for(self, token: str) -> User | None:
        with self.db.Session() as s:
            row = s.get(AuthToken, token_hash(token))
            if row is None or row.expires_at <= utcnow():
                return None
            return s.get(User, row.user_id)

    def delete_account(self, user_id: str, notes) -> dict:
        """Everything the app keeps about the user: answers, mood data, settings, PDFs (text, chunks,
        questions), quiz attempts, sign-in tokens and the account itself."""
        counts = {}
        with self.db.Session.begin() as s:
            counts["quiz_attempts"] = s.execute(delete(QuizAttempt).where(QuizAttempt.user_id == user_id)).rowcount
        docs = notes.documents(user_id)
        for d in docs:  # text, chunks, concepts, questions
            notes.delete_document(user_id, d.id)
        counts["documents"] = len(docs)
        with self.db.Session.begin() as s:
            for name, model in (("answers", AnswerEvent), ("mood_checkins", MoodCheckin),
                                ("mood_signals", MoodSignal), ("coach_log", CoachLog), ("settings", UserSettings),
                                ("feedback", Feedback),
                                ("tokens", AuthToken), ("account", User)):
                counts[name] = s.execute(delete(model).where(model.user_id == user_id)).rowcount
            counts["documents_left"] = len(s.scalars(select(Document.id).where(Document.user_id == user_id)).all())
        return counts


_DUMMY = hash_password("not a real password", salt=b"0" * 16)


def bearer(request: Request) -> str | None:
    h = request.headers.get("authorization", "")
    if h[:7].lower() != "bearer ":
        return None
    return h[7:].strip() or None


async def claimed_users(request: Request) -> set[str]:
    """EVERY user_id a request names: in the query string (repeats too), a JSON body and a form. All of
    them are checked, so `?user_id=me` can't smuggle `{"user_id": "someone-else"}` past the guard."""
    ids = set(request.query_params.getlist("user_id"))
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return ids
    ctype = request.headers.get("content-type", "").lower()
    if ctype.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        try:
            ids |= {str(v) for v in (await request.form()).getlist("user_id")}
        except ValueError:
            pass
        return ids
    # anything else: read it as JSON WHATEVER the content type says. FastAPI parses `application/json`,
    # `application/*+json` (and, if not strict, no content type) as JSON; trusting the header here let
    # `application/vnd.api+json` bodies past this check (fix/m10-guard-json-bypass).
    if await request.body():  # FastAPI has already read and cached the body
        try:
            body = await request.json()
        except ValueError:
            body = None  # not JSON at all: FastAPI won't parse it as JSON either (422)
        if isinstance(body, dict) and "user_id" in body:
            ids.add(str(body["user_id"]))
    return ids


def make_guard(accounts: Accounts, required: bool):
    async def guard(request: Request) -> None:
        """App-wide dependency: who is signed in, and are they asking about themselves?"""
        token = bearer(request)
        # a database read: run it in the thread pool so it doesn't block the event loop
        user = await run_in_threadpool(accounts.user_for, token) if token else None
        if token and user is None:
            raise AuthError(401, "session expired: sign in again")
        request.state.user = user
        if request.url.path in PUBLIC:
            return
        if user is None:
            if required:
                raise AuthError(401, "sign in first")
            return
        if await claimed_users(request) - {user.user_id}:
            raise AuthError(403, "not allowed: that is another user's data")

    return guard
