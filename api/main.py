"""Stress Buddies ML API (Phase 1 M5 + Phase 1b + Phase 2).

Run it:
    uv run uvicorn api.main:app --reload          # then open http://127.0.0.1:8000/docs

Study brain (Phase 1)
    POST /log_answer      store one quiz answer (feeds both models)
    GET  /predict_recall  P(you still remember concept X now) + next review time
    GET  /next_reviews    the review queue: concepts sorted by when they fall below 90% recall
    GET  /mastery         BKT mastery per concept
    POST /weak_spots      low mastery x high exam weight, most urgent first
Mood brain, progress, coach (Phase 1b)
    PUT/GET /settings     opt in to mood tracking, time zone, exam date
    POST /checkin         one-tap check-in: energy + stress (1-5)      [opt-in]
    POST /mood/text       mood of one chat message + distress check (text is never stored)
    GET  /mood            current mood: check-in > chat > study habits [opt-in]
    DELETE /mood          delete all mood data and switch tracking off
    GET  /progress        weekly progress score, streak, trend (plateau / decline detection)
    POST /coach           what to do next: a method + session length, a break, or support (study suggestions
                          are logged for the bandit coach, Phase 4c; COACH_EXPLORE / COACH_POLICY)
Chat with your notes + quizzes (Phase 2)
    POST   /documents               upload a lecture PDF (multipart): text -> chunks -> embeddings
    GET    /documents               the user's PDFs
    DELETE /documents/{id}          delete a PDF's text, chunks and questions
    POST   /chat                    ask about your notes: answer + the pages it cites
    POST   /documents/{id}/quiz     generate questions (each tagged with a concept_id)
    GET    /concepts                the concepts in the user's PDFs, with readable names (for the UI)
    GET    /quiz/next               next questions: fading concepts first (forgetting model), then weak/new
    POST   /quiz/answer             grade an answer and log it through POST /log_answer
Accounts (Phase 3, M10) - every request naming a user_id must carry that user's token (AUTH_REQUIRED=true)
    POST   /auth/signup   username + password (+ invite code) -> token
    POST   /auth/login    -> token;  POST /auth/logout;  GET /auth/me;  PUT /auth/password
    DELETE /auth/account  delete the account and everything stored about the user
The buddy (Phase 3, M9)
    POST /buddy/home      greeting, check-in -> session length, the coach's plan, nudges and wins, in the
                          user's language (the persona: src/stressbuddies/persona/)
Beta (Phase 4)
    POST /feedback        helpful? annoying? too casual? + a comment
    GET  /health          which models and database are in use
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.auth import Accounts, AuthError, bearer, make_guard
from api.buddy_service import BuddyService
from api.db import Database, Document, Feedback
from api.mood_service import MoodBrain
from api.notes_service import NotesService, NotFound
from api.schemas import (
    AnswerIn,
    AnswerOut,
    AuthOut,
    BuddyHomeIn,
    BuddyHomeOut,
    ChatIn,
    ChatOut,
    CheckinIn,
    CheckinOut,
    CoachIn,
    CoachOut,
    ConceptCatalogOut,
    ConceptOut,
    DeleteAccountOut,
    DeleteDocumentOut,
    DeleteMoodOut,
    DocumentListOut,
    DocumentOut,
    FeedbackIn,
    FeedbackOut,
    LoginIn,
    MasteryItem,
    MasteryOut,
    MeOut,
    MoodOut,
    NextReviewsOut,
    PasswordIn,
    ProgressOut,
    QuizAnswerIn,
    QuizAnswerOut,
    QuizGenIn,
    QuizGenOut,
    QuizItem,
    QuizOut,
    RecallOut,
    ReviewItem,
    SettingsIn,
    SettingsOut,
    SignupIn,
    TextIn,
    TextOut,
    WeakSpot,
    WeakSpotsIn,
    WeakSpotsOut,
)
from api.services import StudyBrain, as_utc, to_py
from api.settings import Settings
from stressbuddies import __version__
from stressbuddies.bandit import load_coach_policy
from stressbuddies.mood.states import checkin_state
from stressbuddies.notes.pdf import PdfError
from stressbuddies.persona.voice import resolve_lang


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    brain = StudyBrain(Database(settings.database_url), settings.models_dir, settings.recall_threshold)
    mood = MoodBrain(brain.db, settings.models_dir, brain, text_device=settings.mood_text_device,
                     text_model_kind=settings.mood_text_model,
                     policy=load_coach_policy(settings.models_dir, settings.coach_explore, settings.coach_policy))
    accounts = Accounts(brain.db, settings.signup_code, settings.token_days)
    app = FastAPI(title="Stress Buddies ML API", version=__version__,
                  description="Study brain (forgetting model + knowledge tracing), mood brain, progress "
                              "tracking and a coach for the Stress Buddies study buddy.",
                  dependencies=[Depends(make_guard(accounts, settings.auth_required))])
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])
    notes = NotesService(brain.db, settings.models_dir, brain, settings)
    buddy = BuddyService(brain, mood, notes)
    app.state.brain = brain
    app.state.mood = mood
    app.state.notes = notes

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "database": brain.db.dialect,
                "recall_threshold": brain.threshold,
                "models": {**brain.model_names, "mood_text": mood.text_model_name,
                           "notes_search": f"{notes.embedder_key} ({notes.search_mode})", "llm": notes.llm_name,
                           "coach": mood.policy.name},
                "auth": {"required": settings.auth_required, "invite_code": bool(settings.signup_code)}}

    def record_answer(answer: AnswerIn) -> AnswerOut:
        ev = brain.log_answer(answer.user_id, answer.concept_id, answer.correct, answer.response_time,
                              answer.timestamp, answer.source)
        recall = brain.recall_table(answer.user_id, ev.timestamp).loc[answer.concept_id]
        mastery = brain.mastery_table(answer.user_id, answer.concept_id).iloc[0]
        return AnswerOut(event_id=ev.id, user_id=ev.user_id, concept_id=ev.concept_id,
                         correct=ev.correct, timestamp=ev.timestamp,
                         p_recall_now=float(recall["p_recall"]), mastery=float(mastery["mastery"]),
                         next_review_at=to_py(recall["next_review_at"]))

    @app.post("/log_answer", response_model=AnswerOut, status_code=201)
    def log_answer(answer: AnswerIn) -> AnswerOut:
        return record_answer(answer)

    @app.get("/predict_recall", response_model=RecallOut)
    def predict_recall(user_id: str, concept_id: str,
                       at: datetime | None = Query(None, description="default: now (UTC)")) -> RecallOut:
        at = as_utc(at)
        table = brain.recall_table(user_id, at)
        if table.empty or concept_id not in table.index:
            raise HTTPException(404, f"No answers logged yet for user {user_id!r} on {concept_id!r}")
        r = table.loc[concept_id]
        return RecallOut(user_id=user_id, concept_id=concept_id, at=at, p_recall=float(r["p_recall"]),
                         n_answers=int(r["history_seen"]), n_correct=int(r["history_correct"]),
                         last_review=to_py(r["last_review"]), days_since_last_review=float(r["delta_days"]),
                         next_review_at=to_py(r["next_review_at"]), due=bool(r["due"]),
                         model=brain.recall_model.kind)

    @app.get("/next_reviews", response_model=NextReviewsOut)
    def next_reviews(user_id: str, at: datetime | None = Query(None, description="default: now (UTC)"),
                     horizon_days: float = Query(7.0, ge=0, description="include reviews due within this many days"),
                     limit: int = Query(20, ge=1, le=500)) -> NextReviewsOut:
        at = as_utc(at)
        table = brain.recall_table(user_id, at)
        items = []
        if not table.empty:
            soon = table[table["next_review_at"] <= pd.Timestamp(at + timedelta(days=horizon_days))]
            for concept, r in soon.head(limit).iterrows():
                items.append(ReviewItem(concept_id=concept, p_recall_now=float(r["p_recall"]),
                                        next_review_at=to_py(r["next_review_at"]), due=bool(r["due"]),
                                        n_answers=int(r["history_seen"]), last_review=to_py(r["last_review"])))
        return NextReviewsOut(user_id=user_id, at=at, threshold=brain.threshold, items=items)

    @app.get("/mastery", response_model=MasteryOut)
    def mastery(user_id: str, concept_id: str | None = None) -> MasteryOut:
        table = brain.mastery_table(user_id, concept_id)
        if concept_id is not None and table.empty:
            raise HTTPException(404, f"No answers logged yet for user {user_id!r} on {concept_id!r}")
        items = [MasteryItem(**{k: to_py(v) for k, v in r.items()}) for r in table.to_dict("records")]
        return MasteryOut(user_id=user_id, items=items)

    @app.post("/weak_spots", response_model=WeakSpotsOut)
    def weak_spots(body: WeakSpotsIn) -> WeakSpotsOut:
        table = brain.weak_spots(body.user_id, body.exam_weights, body.top_k)
        items = [WeakSpot(concept_id=r["concept_id"], mastery=r["mastery"], p_recall=r["p_recall"],
                          exam_weight=r["exam_weight"], score=r["score"]) for r in table.to_dict("records")]
        return WeakSpotsOut(user_id=body.user_id, items=items)

    # ---------------------------------------------------------------- Phase 1b
    def settings_out(s) -> SettingsOut:
        return SettingsOut(user_id=s.user_id, mood_tracking=s.mood_tracking, timezone=s.timezone,
                           exam_date=s.exam_date)

    @app.put("/settings", response_model=SettingsOut)
    def put_settings(body: SettingsIn) -> SettingsOut:
        return settings_out(mood.update_settings(body.user_id, body.mood_tracking, body.timezone,
                                                 body.exam_date, body.clear_exam_date))

    @app.get("/settings", response_model=SettingsOut)
    def get_settings(user_id: str) -> SettingsOut:
        return settings_out(mood.settings(user_id))

    @app.post("/checkin", response_model=CheckinOut, status_code=201)
    def checkin(body: CheckinIn) -> CheckinOut:
        if not mood.settings(body.user_id).mood_tracking:
            raise HTTPException(403, "Mood tracking is off for this user. Opt in first: "
                                     "PUT /settings with {\"mood_tracking\": true}.")
        row = mood.add_checkin(body.user_id, body.energy, body.stress, body.timestamp)
        return CheckinOut(id=row.id, user_id=row.user_id, timestamp=row.timestamp, energy=row.energy,
                          stress=row.stress, state=checkin_state(row.energy, row.stress))

    @app.post("/mood/text", response_model=TextOut)
    def mood_text(body: TextIn) -> TextOut:
        r = mood.analyze_message(body.user_id, body.text, body.timestamp)
        return TextOut(**{k: r[k] for k in TextOut.model_fields})

    @app.get("/mood", response_model=MoodOut)
    def get_mood(user_id: str, at: datetime | None = Query(None, description="default: now (UTC)")) -> MoodOut:
        at = as_utc(at)
        return MoodOut(user_id=user_id, at=at, **mood.mood(user_id, at))

    @app.delete("/mood", response_model=DeleteMoodOut)
    def delete_mood(user_id: str) -> DeleteMoodOut:
        return DeleteMoodOut(user_id=user_id, **mood.delete_mood_data(user_id))

    @app.get("/progress", response_model=ProgressOut)
    def progress(user_id: str, at: datetime | None = Query(None, description="default: now (UTC)")) -> ProgressOut:
        at = as_utc(at)
        return ProgressOut(user_id=user_id, at=at, progress=mood.progress(user_id, at))

    @app.post("/coach", response_model=CoachOut)
    def coach(body: CoachIn) -> CoachOut:
        at = as_utc(body.at)
        r = mood.coach(body.user_id, at, body.days_until_exam, body.exam_weights or None, body.message)
        return CoachOut(user_id=body.user_id, at=at, **r)

    # ---------------------------------------------------------------- Phase 2
    def document_out(doc: Document, created: bool = True, n_questions: int | None = None) -> DocumentOut:
        info = doc.info or {}
        if n_questions is None:
            n_questions = notes.question_counts([doc.id]).get(doc.id, 0)
        return DocumentOut(id=doc.id, user_id=doc.user_id, course=doc.course, title=doc.title, filename=doc.filename,
                           n_pages=doc.n_pages, n_chunks=int(info.get("n_chunks", 0)),
                           pages_without_text=info.get("pages_without_text", []),
                           languages=info.get("languages", {}), warnings=info.get("warnings", []),
                           embedder=doc.embedder, created_at=doc.created_at, created=created, n_questions=n_questions)

    @app.post("/documents", response_model=DocumentOut, status_code=201)
    async def upload_document(response: Response, file: UploadFile = File(..., description="a lecture PDF"),
                              user_id: str = Form(..., min_length=1, max_length=64),
                              course: str | None = Form(None, max_length=64, description="e.g. EE2210; concept ids "
                                                        "are shared within a course"),
                              title: str | None = Form(None, max_length=256)) -> DocumentOut:
        limit = int(settings.max_upload_mb * 1024 * 1024)
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"PDF larger than {settings.max_upload_mb:g} MB")
        if not data.lstrip()[:5].startswith(b"%PDF"):
            raise HTTPException(415, "only PDF files are supported")
        try:
            doc, created = await run_in_threadpool(notes.add_document, user_id, file.filename or "notes.pdf", data,
                                                   course, title)
        except PdfError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not created:
            response.status_code = 200
        return document_out(doc, created)

    @app.get("/documents", response_model=DocumentListOut)
    def list_documents(user_id: str) -> DocumentListOut:
        docs = notes.documents(user_id)
        counts = notes.question_counts([d.id for d in docs])
        return DocumentListOut(user_id=user_id, items=[document_out(d, n_questions=counts.get(d.id, 0))
                                                       for d in docs])

    @app.delete("/documents/{document_id}", response_model=DeleteDocumentOut)
    def delete_document(document_id: int, user_id: str) -> DeleteDocumentOut:
        try:
            r = notes.delete_document(user_id, document_id)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        return DeleteDocumentOut(**r, answers_kept=len(brain.user_events(user_id)))

    @app.post("/chat", response_model=ChatOut)
    def chat(body: ChatIn) -> ChatOut:
        # the Phase 1b guardrail runs first: serious distress -> no study answer, support + contacts
        m = mood.analyze_message(body.user_id, body.message, None)
        if m["distress"]:
            return ChatOut(user_id=body.user_id, answer=m["support"]["message"], citations=[], grounded=False,
                           in_notes=False, mode="support",
                           language=resolve_lang(body.lang, body.message),
                           support=m["support"], mood_state=m["state"])
        try:
            ans = notes.chat(body.user_id, body.message, body.document_ids,
                             [t.model_dump() for t in body.history], body.k, body.lang)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        d = ans.to_dict()
        return ChatOut(user_id=body.user_id, answer=d["answer"], citations=d["citations"], grounded=d["grounded"],
                       in_notes=d["in_notes"], mode=d["mode"], language=d["language"], note=d["note"],
                       mood_state=m["state"], retrieved=d["passages"])

    @app.post("/documents/{document_id}/quiz", response_model=QuizGenOut)
    def generate_quiz(document_id: int, body: QuizGenIn) -> QuizGenOut:
        try:
            r = notes.generate_quiz(body.user_id, document_id, body.per_page, body.pages, body.regenerate)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        return QuizGenOut(document_id=r["document_id"], mode=r["mode"], note=r["note"],
                          concepts=[ConceptOut(concept_id=c.concept_id, name=c.name, pages=list(c.pages))
                                    for c in r["concepts"]],
                          n_questions=r["n_questions"], n_rejected=len(r["rejected"]),
                          rejected_reasons=dict(Counter(reason for reason, _ in r["rejected"])))

    @app.get("/concepts", response_model=ConceptCatalogOut)
    def concepts(user_id: str) -> ConceptCatalogOut:
        return ConceptCatalogOut(user_id=user_id, items=notes.concept_catalog(user_id))

    @app.get("/quiz/next", response_model=QuizOut)
    def next_quiz(user_id: str, n: int = Query(5, ge=1, le=50), document_id: int | None = None,
                  concept_id: str | None = Query(None, max_length=128, description="only this concept"),
                  at: datetime | None = Query(None, description="default: now (UTC)")) -> QuizOut:
        at = as_utc(at)
        try:
            items = notes.next_questions(user_id, n, document_id, at, concept_id)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        return QuizOut(user_id=user_id, at=at, items=[QuizItem(**i) for i in items])

    @app.post("/quiz/answer", response_model=QuizAnswerOut)
    def quiz_answer(body: QuizAnswerIn) -> QuizAnswerOut:
        try:
            q, doc, g = notes.grade_answer(body.user_id, body.question_id, body.choice, body.answer)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # every answer goes through the same handler as POST /log_answer -> forgetting model + BKT
        logged = record_answer(AnswerIn(user_id=body.user_id, concept_id=q.concept_id, correct=g.correct,
                                        response_time=body.response_time, timestamp=body.timestamp, source="quiz"))
        notes.record_attempt(body.user_id, q.id, logged.event_id, g.correct, logged.timestamp)
        lang = resolve_lang(body.lang, q.question)  # auto: the question's language
        reaction = buddy.react(body.user_id, q.concept_id, lang, seed=f"{body.user_id}|{logged.event_id}")
        return QuizAnswerOut(question_id=q.id, correct=g.correct, graded_by=g.graded_by, feedback=g.feedback,
                             correct_answer=q.answer, answer_index=q.answer_index, explanation=q.explanation,
                             citation={"document_id": doc.id, "document_title": doc.title, "page": q.page},
                             logged=logged, buddy=reaction)

    # ---------------------------------------------------------------- Phase 3 (M10): accounts
    def signed_in(request: Request):
        user = getattr(request.state, "user", None)
        if user is None:
            raise AuthError(401, "sign in first")
        return user

    @app.post("/auth/signup", response_model=AuthOut, status_code=201)
    def signup(body: SignupIn) -> AuthOut:
        user, token, expires = accounts.signup(body.username, body.password, body.name, body.invite_code)
        return AuthOut(token=token, user_id=user.user_id, name=user.name, expires_at=expires)

    @app.post("/auth/login", response_model=AuthOut)
    def login(body: LoginIn) -> AuthOut:
        user, token, expires = accounts.login(body.username, body.password)
        return AuthOut(token=token, user_id=user.user_id, name=user.name, expires_at=expires)

    @app.post("/auth/logout", status_code=204)
    def logout(request: Request) -> Response:
        signed_in(request)
        accounts.logout(bearer(request))
        return Response(status_code=204)

    @app.get("/auth/me", response_model=MeOut)
    def me(request: Request) -> MeOut:
        user = signed_in(request)
        return MeOut(user_id=user.user_id, name=user.name, created_at=user.created_at)

    @app.put("/auth/password", status_code=204)
    def change_password(body: PasswordIn, request: Request) -> Response:
        user = signed_in(request)
        accounts.change_password(user.user_id, body.current, body.new, keep_token=bearer(request))
        return Response(status_code=204)

    @app.delete("/auth/account", response_model=DeleteAccountOut)
    def delete_account(request: Request) -> DeleteAccountOut:
        user = signed_in(request)
        return DeleteAccountOut(user_id=user.user_id, deleted=accounts.delete_account(user.user_id, notes))

    # ---------------------------------------------------------------- Phase 4: beta feedback
    @app.post("/feedback", response_model=FeedbackOut, status_code=201)
    def feedback(body: FeedbackIn) -> FeedbackOut:
        if body.helpful is None and body.annoying is None and body.tone is None and not body.comment.strip():
            raise HTTPException(422, "empty feedback")
        row = Feedback(user_id=body.user_id, timestamp=as_utc(None), helpful=body.helpful, annoying=body.annoying,
                       tone=body.tone, comment=body.comment.strip(), lang=body.lang)
        with brain.db.Session.begin() as s:
            s.add(row)
        return FeedbackOut(id=row.id, user_id=row.user_id, timestamp=row.timestamp)

    # ---------------------------------------------------------------- Phase 3 (M9): the buddy
    @app.post("/buddy/home", response_model=BuddyHomeOut)
    def buddy_home(body: BuddyHomeIn) -> BuddyHomeOut:
        at = as_utc(body.at)
        r = buddy.home(body.user_id, body.lang, body.name, body.energy, body.stress, at, body.exam_weights)
        return BuddyHomeOut(user_id=body.user_id, at=at, **r)

    return app


def __getattr__(name: str):
    """`uvicorn api.main:app` builds the app on first access (importing create_app has no side effects)."""
    if name == "app":
        globals()["app"] = application = create_app()
        application.state.mood.warm_up()  # the real server loads the chat-mood model in the background
        application.state.notes.warm_up()  # ... and the notes embedding model
        return application
    raise AttributeError(name)
