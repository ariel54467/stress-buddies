"""Database layer.

answer_events   every quiz answer, in the same shape as the public datasets (user_id, concept_id,
                timestamp, correct, response_time), so our own data plugs straight into retraining
                later (stressbuddies.events.training_rows)
user_settings   mood-tracking opt-in, time zone, exam date (Phase 1b)
mood_checkins   one-tap check-ins: energy and stress, 1-5         } only stored when the user opted in;
mood_signals    the mood state read from a chat message - never   } DELETE /mood removes them
                the message text itself
documents       uploaded lecture PDFs (Phase 2); the file itself is not kept, only its text
doc_chunks      searchable pieces of a PDF (a page or part of a page) + their embedding: a pgvector
                `vector` on PostgreSQL (searched with the <=> cosine-distance operator), bytes on SQLite
doc_concepts    the concepts a PDF teaches; concept_id is what answer_events.concept_id uses
quiz_questions  generated questions, each tagged with a concept_id and the page it comes from
quiz_attempts   which question an answer event came from (so a quiz doesn't repeat itself)
users           accounts (Phase 3, M10): username = the user_id every other table uses, display name,
                scrypt password hash
auth_tokens     sign-in tokens, one per device; only their SHA-256 is stored
feedback        beta feedback (Phase 4): helpful? annoying? too casual? + a comment
coach_log       every study suggestion the coach showed (Phase 4c): the situation it saw, the rule's method,
                the method shown and the probability it had, for the bandit (stressbuddies/bandit.py). The
                mood is stored only for users who opted in; DELETE /mood deletes these rows

PostgreSQL in production (DATABASE_URL=postgresql+psycopg://...), SQLite for local dev and tests.
api/sql/schema.sql has the same tables as plain Postgres DDL.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    create_engine,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator):
    """Always hand back timezone-aware UTC datetimes (SQLite itself has no time zones)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        value = (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC)
        return value.replace(tzinfo=None) if dialect.name == "sqlite" else value

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Embedding(TypeDecorator):
    """A float32 vector: pgvector's `vector` type on PostgreSQL, raw bytes on SQLite. No fixed dimension,
    so switching the embedding model needs no migration (documents.embedder says which model made it)."""

    impl = LargeBinary
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import VECTOR

            return dialect.type_descriptor(VECTOR())
        return dialect.type_descriptor(LargeBinary())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32).ravel()
        return arr if dialect.name == "postgresql" else arr.tobytes()

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return np.asarray(value, dtype=np.float32)
        return np.frombuffer(value, dtype=np.float32).copy()


class Base(DeclarativeBase):
    pass


class AnswerEvent(Base):
    __tablename__ = "answer_events"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True,
                                    autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(128), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    response_time: Mapped[float | None] = mapped_column(Float, nullable=True)  # seconds
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="quiz")

    __table_args__ = (
        Index("ix_answer_events_user_time", "user_id", "timestamp"),
        Index("ix_answer_events_concept_time", "concept_id", "timestamp"),
    )


_ID = BigInteger().with_variant(Integer, "sqlite")


class UserSettings(Base):
    __tablename__ = "user_settings"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    mood_tracking: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)  # opt-in
    timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="Asia/Taipei")
    exam_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class MoodCheckin(Base):
    __tablename__ = "mood_checkins"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    energy: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # 1-5
    stress: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # 1-5

    __table_args__ = (Index("ix_mood_checkins_user_time", "user_id", "timestamp"),)


class MoodSignal(Base):
    __tablename__ = "mood_signals"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    distress: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (Index("ix_mood_signals_user_time", "user_id", "timestamp"),)


# ----------------------------------------------------------------------- Phase 2: notes + quizzes
class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    course: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    filename: Mapped[str] = mapped_column(String(256), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    n_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    embedder: Mapped[str] = mapped_column(String(64), nullable=False)
    info: Mapped[dict] = mapped_column(JSON, nullable=False)  # warnings, pages without text, languages
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    __table_args__ = (Index("ix_documents_user", "user_id", "created_at"),)


class DocChunk(Base):
    __tablename__ = "doc_chunks"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(_ID, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    heading: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    lang: Mapped[str] = mapped_column(String(8), nullable=False)
    embedding: Mapped[np.ndarray] = mapped_column(Embedding(), nullable=False)

    __table_args__ = (Index("ix_doc_chunks_document", "document_id", "chunk_index"),)


class DocConcept(Base):
    __tablename__ = "doc_concepts"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(_ID, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    pages: Mapped[list] = mapped_column(JSON, nullable=False)

    __table_args__ = (Index("ix_doc_concepts_document", "document_id"),
                      Index("ix_doc_concepts_concept", "concept_id"))


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(_ID, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    concept_id: Mapped[str] = mapped_column(String(128), nullable=False)
    kind: Mapped[str] = mapped_column(String(8), nullable=False)  # mcq / short
    question: Mapped[str] = mapped_column(Text, nullable=False)
    options: Mapped[list] = mapped_column(JSON, nullable=False)
    answer_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    lang: Mapped[str] = mapped_column(String(8), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)  # claude / rules
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    __table_args__ = (Index("ix_quiz_questions_document", "document_id"),
                      Index("ix_quiz_questions_concept", "concept_id"))


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    question_id: Mapped[int] = mapped_column(_ID, ForeignKey("quiz_questions.id", ondelete="CASCADE"),
                                             nullable=False)
    event_id: Mapped[int] = mapped_column(_ID, nullable=False)  # the answer_events row it was logged as
    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    __table_args__ = (Index("ix_quiz_attempts_user_time", "user_id", "timestamp"),
                      Index("ix_quiz_attempts_question", "question_id"))


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # the username, lower case
    name: Mapped[str] = mapped_column(String(64), nullable=False)  # what the buddy calls you
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)  # scrypt$n$r$p$salt$hash
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class AuthToken(Base):
    __tablename__ = "auth_tokens"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)  # sha256 hex of the bearer token
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    __table_args__ = (Index("ix_auth_tokens_user", "user_id"),)


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    helpful: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)  # 1-5
    annoying: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)  # 1-5
    tone: Mapped[str | None] = mapped_column(String(16), nullable=True)  # too_casual / just_right / too_formal
    comment: Mapped[str] = mapped_column(Text, nullable=False, default="")
    lang: Mapped[str | None] = mapped_column(String(8), nullable=True)  # the buddy's language at the time

    __table_args__ = (Index("ix_feedback_user", "user_id", "timestamp"),)


class CoachLog(Base):
    __tablename__ = "coach_log"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    rule: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # coach.py rule 2-11
    rule_method: Mapped[str] = mapped_column(String(32), nullable=False)  # what the rule picked
    method: Mapped[str] = mapped_column(String(32), nullable=False)  # what was shown
    propensity: Mapped[float] = mapped_column(Float, nullable=False)  # P(method) under the policy in use
    policy: Mapped[str] = mapped_column(String(16), nullable=False)  # rules / bandit / explore
    # mood (null unless opted in), days_until_exam, trend, fading_concepts, local_hour
    context: Mapped[dict] = mapped_column(JSON, nullable=False)

    __table_args__ = (Index("ix_coach_log_user_time", "user_id", "timestamp"),)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool  # one shared in-memory DB
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True)


class Database:
    def __init__(self, url: str):
        self.url = url
        self.engine = make_engine(url)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        if self.engine.dialect.name == "postgresql":  # pgvector, for doc_chunks.embedding
            with self.engine.begin() as c:
                c.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        Base.metadata.create_all(self.engine)

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name
