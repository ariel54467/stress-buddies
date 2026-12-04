"""Request / response models (they also generate the interactive docs at /docs)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator

UserId = Field(min_length=1, max_length=64, examples=["student-1"])
# the buddy's language: auto = follow how the user writes; mixed = 中文 with English technical terms
Lang = Literal["auto", "en", "zh", "mixed"]
ConceptId = Field(min_length=1, max_length=128, examples=["op-amps"])


class AnswerIn(BaseModel):
    user_id: str = UserId
    concept_id: str = ConceptId
    correct: bool
    response_time: float | None = Field(default=None, ge=0, description="seconds to answer")
    timestamp: datetime | None = Field(default=None, description="when it was answered (default: now, UTC)")
    source: str = Field(default="quiz", max_length=32, examples=["quiz", "flashcard"])


class AnswerOut(BaseModel):
    event_id: int
    user_id: str
    concept_id: str
    correct: bool
    timestamp: datetime
    p_recall_now: float = Field(description="P(remember) right after this answer")
    mastery: float = Field(description="BKT P(knows the concept) after this answer")
    next_review_at: datetime


class RecallOut(BaseModel):
    user_id: str
    concept_id: str
    at: datetime
    p_recall: float = Field(description="P(you still remember this concept at `at`)")
    n_answers: int
    n_correct: int
    last_review: datetime
    days_since_last_review: float
    next_review_at: datetime = Field(description="when predicted recall drops below the threshold")
    due: bool
    model: str


class ReviewItem(BaseModel):
    concept_id: str
    p_recall_now: float
    next_review_at: datetime
    due: bool
    n_answers: int
    last_review: datetime


class NextReviewsOut(BaseModel):
    user_id: str
    at: datetime
    threshold: float
    items: list[ReviewItem]


class MasteryItem(BaseModel):
    concept_id: str
    mastery: float = Field(description="BKT P(knows it)")
    mastered: bool = Field(description="mastery >= 0.95 (classic BKT rule)")
    n_answers: int
    accuracy: float
    params: str = Field(description="'concept' = fitted for this concept; 'personal' = new concept, start "
                                    "from your accuracy elsewhere + other users' accuracy here; 'default' = "
                                    "population prior")
    start: float | None = Field(default=None, description="P(knows it) before the first answer")


class MasteryOut(BaseModel):
    user_id: str
    items: list[MasteryItem]


class WeakSpotsIn(BaseModel):
    user_id: str = UserId
    exam_weights: dict[str, float] = Field(default_factory=dict,
                                           description="concept_id -> weight, e.g. % of the exam")
    top_k: int = Field(default=5, ge=1, le=100)


class WeakSpot(BaseModel):
    concept_id: str
    mastery: float
    p_recall: float
    exam_weight: float
    score: float = Field(description="exam_weight * (1 - mastery * p_recall); higher = study this first")


class WeakSpotsOut(BaseModel):
    user_id: str
    items: list[WeakSpot]


# ---------------------------------------------------------------- Phase 1b: mood, progress, coach
class SettingsIn(BaseModel):
    user_id: str = UserId
    mood_tracking: bool | None = Field(default=None, description="opt in (true) / out (false) of mood tracking")
    timezone: str | None = Field(default=None, examples=["Asia/Taipei"], description="IANA time zone name")
    exam_date: date | None = Field(default=None, description="next exam (local date)")
    clear_exam_date: bool = False

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                ZoneInfo(v)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"unknown time zone {v!r}") from exc
        return v


class SettingsOut(BaseModel):
    user_id: str
    mood_tracking: bool
    timezone: str
    exam_date: date | None


class CheckinIn(BaseModel):
    user_id: str = UserId
    energy: int = Field(ge=1, le=5, description="1 = empty battery, 5 = full")
    stress: int = Field(ge=1, le=5, description="1 = relaxed, 5 = very stressed")
    timestamp: datetime | None = None


class CheckinOut(BaseModel):
    id: int
    user_id: str
    timestamp: datetime
    energy: int
    stress: int
    state: str = Field(description="what this check-in means for the coach")


class TextIn(BaseModel):
    user_id: str = UserId
    text: str = Field(min_length=1, max_length=2000, examples=["好累喔，今天讀不下去了"])
    timestamp: datetime | None = None


class TextOut(BaseModel):
    state: str
    confidence: float
    probabilities: dict[str, float]
    fatigue_words: bool
    distress: bool = Field(description="separate, conservative check; true = stop study tips, show support")
    support: dict[str, Any] | None = None
    stored: bool = Field(description="true only with mood tracking on; the text itself is never stored")
    model: str


class MoodOut(BaseModel):
    user_id: str
    at: datetime
    tracking: bool
    reading: dict[str, Any] | None = Field(description="state, confidence, source, reasons, energy, stress")
    behaviour: dict[str, Any] | None


class DeleteMoodOut(BaseModel):
    user_id: str
    checkins_deleted: int
    signals_deleted: int
    coach_log_deleted: int = Field(default=0, description="the coach's logged suggestions (they hold the mood)")
    mood_tracking: bool


class ProgressOut(BaseModel):
    user_id: str
    at: datetime
    progress: dict[str, Any]


class CoachIn(BaseModel):
    user_id: str = UserId
    days_until_exam: float | None = Field(default=None, ge=0, description="default: from the saved exam date")
    exam_weights: dict[str, float] = Field(default_factory=dict, description="concept_id -> weight")
    message: str | None = Field(default=None, max_length=2000, description="latest chat message, if any")
    at: datetime | None = None


class CoachOut(BaseModel):
    user_id: str
    at: datetime
    recommendation: dict[str, Any] = Field(description="rule, kind (study/break/support), method, minutes, "
                                                       "break_type, focus, message, reasons; policy (rules / "
                                                       "explore / bandit), rule_method, log_id (Phase 4c)")
    inputs: dict[str, Any]


# ---------------------------------------------------------------- Phase 2: notes, chat, quizzes
class DocumentOut(BaseModel):
    id: int
    user_id: str
    course: str = Field(description="concept ids of this document start with '<course>:'")
    title: str
    filename: str
    n_pages: int
    n_chunks: int
    pages_without_text: list[int] = Field(description="figures or scans: their content can't be searched (no OCR)")
    languages: dict[str, int] = Field(description="pages per language: en / zh / mixed")
    warnings: list[str]
    embedder: str
    created_at: datetime
    created: bool = Field(default=True, description="false = the same PDF was already uploaded; nothing re-done")
    n_questions: int = 0


class DocumentListOut(BaseModel):
    user_id: str
    items: list[DocumentOut]


class DeleteDocumentOut(BaseModel):
    document_id: int
    chunks_deleted: int
    questions_deleted: int
    answers_kept: int = Field(description="answer events stay in the learning history (they are not the PDF)")


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)


class ChatIn(BaseModel):
    user_id: str = UserId
    message: str = Field(min_length=1, max_length=2000, examples=["Laplace transform 的 ROC 是什麼？"])
    document_ids: list[int] | None = Field(default=None, description="search only these PDFs (default: all)")
    history: list[ChatTurn] = Field(default_factory=list, max_length=20,
                                    description="earlier turns of this chat (the server stores no chat text)")
    k: int = Field(default=6, ge=1, le=12, description="how many pages to read before answering")
    lang: Lang = Field(default="auto", description="reply language; auto = the language of the message")


class CitationOut(BaseModel):
    n: int = Field(description="the [n] marker in the answer")
    document_id: int
    document_title: str
    page: int
    quote: str = Field(description="the cited text from that page")


class ChatOut(BaseModel):
    user_id: str
    answer: str
    citations: list[CitationOut]
    grounded: bool = Field(description="the answer cites the user's notes")
    in_notes: bool = Field(description="search found a page that looks relevant")
    mode: str = Field(description="claude | offline (quotes from the notes) | support (distress: no study tips)")
    language: str = Field(description="the reply language: en | zh | mixed")
    note: str | None = None
    support: dict[str, Any] | None = Field(default=None, description="counselling contacts when distress is detected")
    mood_state: str | None = Field(default=None, description="mood read from this message (stored only if opted in)")
    retrieved: list[dict[str, Any]] = Field(default_factory=list, description="pages searched: document, page, "
                                                                               "similarity")


class QuizGenIn(BaseModel):
    user_id: str = UserId
    per_page: int = Field(default=2, ge=1, le=4, description="questions per page")
    pages: list[int] | None = Field(default=None, description="only these pages (default: all)")
    regenerate: bool = Field(default=False, description="replace this document's existing questions")


class ConceptOut(BaseModel):
    concept_id: str
    name: str
    pages: list[int]


class QuizGenOut(BaseModel):
    document_id: int
    mode: str = Field(description="claude | rules (offline) | existing (already generated)")
    note: str | None = None
    concepts: list[ConceptOut]
    n_questions: int
    n_rejected: int = Field(description="generated questions that failed validation and were dropped")
    rejected_reasons: dict[str, int] = Field(default_factory=dict)


class ConceptDocOut(BaseModel):
    document_id: int
    document_title: str
    pages: list[int]


class ConceptCatalogItem(BaseModel):
    concept_id: str
    name: str
    course: str
    documents: list[ConceptDocOut]
    n_questions: int


class ConceptCatalogOut(BaseModel):
    user_id: str
    items: list[ConceptCatalogItem]


class QuizItem(BaseModel):
    question_id: int
    document_id: int
    document_title: str
    page: int
    concept_id: str
    concept_name: str
    kind: str = Field(description="mcq (answer with `choice`) or short (answer with text)")
    question: str
    options: list[str]
    reason: str = Field(description="why this question now: review (fading) / weak spot / new / practice")
    reason_kind: str = Field(default="practice", description="review | weak | new | practice | fresh")
    p_recall: float | None = None
    mastery: float | None = None


class QuizOut(BaseModel):
    user_id: str
    at: datetime
    items: list[QuizItem]


class QuizAnswerIn(BaseModel):
    user_id: str = UserId
    question_id: int
    choice: int | None = Field(default=None, ge=0, le=3, description="multiple choice: index of the option")
    answer: str | None = Field(default=None, max_length=500, description="short answer text")
    response_time: float | None = Field(default=None, ge=0, description="seconds to answer")
    timestamp: datetime | None = None
    lang: Lang = Field(default="auto", description="language of the buddy's reaction; auto = the question's")


class QuizAnswerOut(BaseModel):
    question_id: int
    correct: bool
    graded_by: str = Field(description="choice | rules | claude")
    feedback: str
    correct_answer: str
    answer_index: int | None
    explanation: str
    citation: dict[str, Any] = Field(description="document_id, document_title, page")
    logged: AnswerOut = Field(description="what POST /log_answer recorded: recall + mastery after this answer")
    buddy: dict[str, str] | None = Field(default=None, description="the buddy's reaction: kind (mastered / streak / "
                                                                     "remembered / right / wrong) + message")


# ---------------------------------------------------------------- Phase 3 (M9): the buddy
class BuddyHomeIn(BaseModel):
    user_id: str = UserId
    lang: Lang = "auto"
    name: str = Field(default="", max_length=40, description="what the buddy calls the user")
    energy: int | None = Field(default=None, ge=1, le=5, description="check-in: 1 = 🪫 dead, 5 = 🔋 full")
    stress: int | None = Field(default=None, ge=1, le=5, description="check-in: 1 = relaxed, 5 = very stressed")
    exam_weights: dict[str, float] = Field(default_factory=dict)
    at: datetime | None = None


class BuddyHomeOut(BaseModel):
    user_id: str
    at: datetime
    lang: str
    greeting: str
    headline: str
    checkin: dict[str, Any] = Field(description="prompt, done_today (null = mood tracking off), reply, stored")
    plan: dict[str, Any] = Field(description="the coach's recommendation in the buddy's voice + session "
                                             "(quick / full / break: minutes, questions)")
    nudges: list[dict[str, Any]] = Field(description="concepts about to be forgotten + P(forget) by a named day")
    wins: list[dict[str, Any]] = Field(description="praise from real data, most important first")
    streak_days: int
    exam: dict[str, Any]
    inputs: dict[str, Any]


# ---------------------------------------------------------------- Phase 3 (M10): accounts
class SignupIn(BaseModel):
    username: str = Field(min_length=3, max_length=32, examples=["ryl"], description="3-32 letters, digits, - or _")
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(default="", max_length=40, description="what the buddy calls you")
    invite_code: str | None = Field(default=None, max_length=64, description="needed if the server sets SIGNUP_CODE")


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class AuthOut(BaseModel):
    token: str = Field(description="send as `Authorization: Bearer <token>`")
    user_id: str
    name: str
    expires_at: datetime


class PasswordIn(BaseModel):
    current: str = Field(min_length=1, max_length=128)
    new: str = Field(min_length=8, max_length=128)


class MeOut(BaseModel):
    user_id: str
    name: str
    created_at: datetime


class DeleteAccountOut(BaseModel):
    user_id: str
    deleted: dict[str, int]


# ---------------------------------------------------------------- Phase 4: beta feedback
class FeedbackIn(BaseModel):
    user_id: str = UserId
    helpful: int | None = Field(default=None, ge=1, le=5, description="1 = not at all, 5 = very")
    annoying: int | None = Field(default=None, ge=1, le=5, description="1 = not at all, 5 = very")
    tone: Literal["too_casual", "just_right", "too_formal"] | None = None
    comment: str = Field(default="", max_length=1000)
    lang: str | None = Field(default=None, max_length=8)


class FeedbackOut(BaseModel):
    id: int
    user_id: str
    timestamp: datetime
