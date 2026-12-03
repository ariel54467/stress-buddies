"""Phase 2 behind the endpoints: upload a lecture PDF, chat with it (answers cite pages), and quizzes whose
answers go through the same path as POST /log_answer, so the forgetting model and BKT pick them up.

Search: the question is embedded once; on PostgreSQL pgvector ranks the user's chunks by cosine distance
(`embedding <=> query`, exact scan: a student's notes are a few thousand chunks at most), on SQLite NumPy
does the same. In hybrid mode, BM25 keyword scores over the same chunks are fused in (RRF).

Privacy: the PDF file is not kept (only its text, for search and quizzes); chat messages are not stored;
DELETE /documents/{id} removes the text, chunks, concepts and questions. Answers stay in the learning log.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import zip_longest
from pathlib import Path

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy import text as sql

from api.db import Database, DocChunk, DocConcept, Document, QuizAttempt, QuizQuestion
from api.services import StudyBrain, as_utc, utcnow
from stressbuddies.coach import DAILY_REVIEW_CAP
from stressbuddies.notes.chat import ChatAnswer, Passage, answer_question
from stressbuddies.notes.chunking import NAVIGATION_PENALTY, Chunk, chunk_pages, embedding_text, is_navigation
from stressbuddies.notes.embed import load_embedder
from stressbuddies.notes.llm import LLMConfig, make_client
from stressbuddies.notes.pdf import PdfError, parse_pdf
from stressbuddies.notes.quiz import Concept, Grade, Question, build_quiz, course_key, grade
from stressbuddies.notes.retrieval import BM25, rrf
from stressbuddies.notes.text import approx_tokens, tokens
from stressbuddies.tracing.bkt import MASTERY_THRESHOLD

log = logging.getLogger(__name__)
WEAK_MASTERY = 0.6
RECENT_CORRECT = timedelta(minutes=30)  # don't re-ask a question answered right this recently
# used only when models/notes_retrieval.json has no calibrated threshold for the embedder in use
FALLBACK_MIN_SIMILARITY = {"hashing": 0.15}


class NotFound(LookupError):
    pass


def load_retrieval_config(models_dir: Path) -> dict:
    path = Path(models_dir) / "notes_retrieval.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass
class _Index:
    """One user's searchable chunks (for the selected documents), cached until their documents change."""

    version: int
    rows: list  # (chunk_id, document_id, document_title, page, heading, text)
    bm25: BM25 | None
    emb: np.ndarray | None  # SQLite only; on PostgreSQL pgvector does the vector search
    navigation: np.ndarray  # 1.0 for title / outline / summary pages (ranked a little lower)


class NotesService:
    def __init__(self, db: Database, models_dir: Path, study: StudyBrain, settings):
        cfg = load_retrieval_config(models_dir)
        self.db, self.study = db, study
        self.embedder_key = settings.notes_embedder or cfg.get("embedder") or "hashing"
        self.search_mode = cfg.get("mode", "hybrid") if cfg.get("embedder") == self.embedder_key else "hybrid"
        thresholds = cfg.get("thresholds", {})
        self.min_similarity = float(thresholds.get(self.embedder_key,
                                                   FALLBACK_MIN_SIMILARITY.get(self.embedder_key, 0.5)))
        self.device = settings.notes_device
        self.llm_cfg = LLMConfig(mode=settings.llm_mode, model=settings.llm_model,
                                 chat_effort=settings.llm_chat_effort, quiz_effort=settings.llm_quiz_effort)
        self._client, self._client_made = None, False
        self._embedder = None
        self._lock = threading.Lock()
        self._versions: dict[str, int] = {}
        self._indexes: dict[tuple, _Index] = {}

    # ----- models ------------------------------------------------------------------------------
    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                self._embedder = load_embedder(self.embedder_key, self.device)
            return self._embedder

    def warm_up(self) -> threading.Thread:
        t = threading.Thread(target=lambda: self.embedder, name="notes-embedder-warm-up", daemon=True)
        t.start()
        return t

    @property
    def client(self):
        if not self._client_made:
            self._client, self._client_made = make_client(self.llm_cfg), True
        return self._client

    @property
    def llm_name(self) -> str:
        return f"{self.llm_cfg.model} (Claude API)" if self.client is not None else "offline (no Claude credentials)"

    def _bump(self, user_id: str) -> None:
        self._versions[user_id] = self._versions.get(user_id, 0) + 1

    # ----- documents -----------------------------------------------------------------------------
    def add_document(self, user_id: str, filename: str, data: bytes, course: str | None = None,
                     title: str | None = None) -> tuple[Document, bool]:
        """Parse, chunk, embed and store a PDF. Returns (document, created); the same file uploaded again
        by the same user returns the existing document."""
        sha = hashlib.sha256(data).hexdigest()
        with self.db.Session() as s:
            old = s.scalars(select(Document).where(Document.user_id == user_id, Document.sha256 == sha)).first()
        if old is not None:
            return old, False
        parsed = parse_pdf(data, filename)
        chunks = chunk_pages(parsed.pages)
        if not chunks:
            raise PdfError("no text found in the PDF")
        doc_title = (title or parsed.title).strip()[:256]
        vecs = self.embedder.embed_passages([embedding_text(c.text, doc_title) for c in chunks])
        info = {"warnings": parsed.warnings, "pages_without_text": parsed.pages_without_text,
                "languages": dict(Counter(p.lang for p in parsed.pages if p.text)), "n_chunks": len(chunks)}
        doc = Document(user_id=user_id, course=course_key(course), title=doc_title,
                       filename=Path(filename or "notes.pdf").name[:256], sha256=sha, n_pages=len(parsed.pages),
                       embedder=self.embedder_key, info=info, created_at=utcnow())
        with self.db.Session.begin() as s:
            s.add(doc)
            s.flush()
            s.add_all([DocChunk(document_id=doc.id, chunk_index=c.index, page=c.page, heading=c.heading,
                                text=c.text, lang=c.lang, embedding=v) for c, v in zip(chunks, vecs, strict=True)])
        self._bump(user_id)
        return doc, True

    def documents(self, user_id: str) -> list[Document]:
        with self.db.Session() as s:
            return list(s.scalars(select(Document).where(Document.user_id == user_id)
                                  .order_by(Document.created_at, Document.id)))

    def document(self, user_id: str, document_id: int) -> Document:
        with self.db.Session() as s:
            doc = s.get(Document, document_id)
        if doc is None or doc.user_id != user_id:
            raise NotFound(f"no document {document_id} for user {user_id!r}")
        return doc

    def question_counts(self, document_ids: list[int]) -> dict[int, int]:
        if not document_ids:
            return {}
        with self.db.Session() as s:
            rows = s.execute(select(QuizQuestion.document_id, func.count()).where(
                QuizQuestion.document_id.in_(document_ids)).group_by(QuizQuestion.document_id)).all()
        return {d: n for d, n in rows}

    def delete_document(self, user_id: str, document_id: int) -> dict:
        doc = self.document(user_id, document_id)
        with self.db.Session.begin() as s:  # explicit deletes: SQLite does not enforce ON DELETE CASCADE
            qids = select(QuizQuestion.id).where(QuizQuestion.document_id == doc.id)
            s.execute(delete(QuizAttempt).where(QuizAttempt.question_id.in_(qids)))
            n_q = s.execute(delete(QuizQuestion).where(QuizQuestion.document_id == doc.id)).rowcount
            s.execute(delete(DocConcept).where(DocConcept.document_id == doc.id))
            n_c = s.execute(delete(DocChunk).where(DocChunk.document_id == doc.id)).rowcount
            s.execute(delete(Document).where(Document.id == doc.id))
        self._bump(user_id)
        return {"document_id": doc.id, "chunks_deleted": n_c, "questions_deleted": n_q}

    def _chunks(self, document_id: int) -> list[Chunk]:
        with self.db.Session() as s:
            rows = s.execute(select(DocChunk.chunk_index, DocChunk.page, DocChunk.heading, DocChunk.text,
                                    DocChunk.lang).where(DocChunk.document_id == document_id)
                             .order_by(DocChunk.chunk_index)).all()
        return [Chunk(i, p, h, t, lang, approx_tokens(t)) for i, p, h, t, lang in rows]

    def _reembed(self, doc: Document) -> None:
        """Documents embedded by another model (the served model changed) are re-embedded on first search."""
        with self.db.Session.begin() as s:
            chunks = list(s.scalars(select(DocChunk).where(DocChunk.document_id == doc.id)
                                    .order_by(DocChunk.chunk_index)))
            vecs = self.embedder.embed_passages([embedding_text(c.text, doc.title) for c in chunks])
            for c, v in zip(chunks, vecs, strict=True):
                c.embedding = v
            s.get(Document, doc.id).embedder = self.embedder_key
        self._bump(doc.user_id)

    # ----- search + chat ---------------------------------------------------------------------------
    def _index(self, user_id: str, doc_ids: tuple[int, ...]) -> _Index:
        version = self._versions.get(user_id, 0)
        hit = self._indexes.get((user_id, doc_ids))
        if hit is not None and hit.version == version:
            return hit
        sqlite = self.db.dialect != "postgresql"
        cols = [DocChunk.id, DocChunk.document_id, Document.title, DocChunk.page, DocChunk.heading, DocChunk.text]
        with self.db.Session() as s:
            rows = s.execute(select(*cols, *([DocChunk.embedding] if sqlite else []))
                             .join(Document, Document.id == DocChunk.document_id)
                             .where(DocChunk.document_id.in_(doc_ids))
                             .order_by(DocChunk.document_id, DocChunk.chunk_index)).all()
        bm25 = BM25([tokens(embedding_text(r[5], r[2])) for r in rows]) if self.search_mode != "dense" else None
        emb = np.stack([r[6] for r in rows]) if sqlite and rows else None
        nav = np.array([is_navigation(r[4], r[3], r[5]) for r in rows], dtype=np.float64)
        idx = _Index(version, [tuple(r[:6]) for r in rows], bm25, emb, nav)
        if len(self._indexes) > 256:
            self._indexes.clear()
        self._indexes[(user_id, doc_ids)] = idx
        return idx

    def _dense_pg(self, qvec: np.ndarray, doc_ids: tuple[int, ...], idx: _Index) -> np.ndarray:
        """Cosine similarity of every chunk, computed by pgvector inside PostgreSQL."""
        q = "[" + ",".join(f"{x:.7g}" for x in qvec) + "]"
        stmt = sql("SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM doc_chunks "
                   "WHERE document_id = ANY(:ids) ORDER BY embedding <=> CAST(:q AS vector) LIMIT :lim")
        with self.db.engine.connect() as c:
            found = dict(c.execute(stmt, {"q": q, "ids": list(doc_ids), "lim": len(idx.rows)}).all())
        return np.array([found.get(r[0], -1.0) for r in idx.rows], dtype=np.float64)

    def search(self, user_id: str, query: str, document_ids: list[int] | None = None, k: int = 6) -> list[Passage]:
        docs = self.documents(user_id)
        if document_ids:
            wanted = set(document_ids)
            missing = wanted - {d.id for d in docs}
            if missing:
                raise NotFound(f"no document(s) {sorted(missing)} for user {user_id!r}")
            docs = [d for d in docs if d.id in wanted]
        if not docs:
            return []
        for d in docs:
            if d.embedder != self.embedder_key:
                self._reembed(d)
        doc_ids = tuple(sorted(d.id for d in docs))
        idx = self._index(user_id, doc_ids)
        if not idx.rows:
            return []
        qvec = self.embedder.embed_queries([query])[0]
        sims = self._dense_pg(qvec, doc_ids, idx) if idx.emb is None else idx.emb @ qvec
        ranked = sims - NAVIGATION_PENALTY * idx.navigation  # `similarity` below stays the raw value
        if self.search_mode == "dense":
            score = ranked
        else:
            keyword = idx.bm25.scores(tokens(query))
            score = keyword if self.search_mode == "bm25" else rrf(ranked, keyword)
        order = np.argsort(-score, kind="stable")[:k]
        return [Passage(document_id=idx.rows[i][1], document_title=idx.rows[i][2], page=idx.rows[i][3],
                        heading=idx.rows[i][4], text=idx.rows[i][5], similarity=float(sims[i]),
                        chunk_id=idx.rows[i][0]) for i in order]

    def chat(self, user_id: str, message: str, document_ids: list[int] | None = None,
             history: list[dict] | None = None, k: int = 6, lang: str = "auto") -> ChatAnswer:
        passages = self.search(user_id, message, document_ids, k)
        return answer_question(message, passages, self.min_similarity, client=self.client, cfg=self.llm_cfg,
                               history=history, lang_choice=lang)

    def concept_names(self, user_id: str) -> dict[str, str]:
        with self.db.Session() as s:
            rows = s.execute(select(DocConcept.concept_id, DocConcept.name).join(
                Document, Document.id == DocConcept.document_id).where(Document.user_id == user_id)).all()
        return dict(rows)

    # ----- quizzes ---------------------------------------------------------------------------------
    def concepts(self, document_ids: list[int]) -> list[DocConcept]:
        if not document_ids:
            return []
        with self.db.Session() as s:
            return list(s.scalars(select(DocConcept).where(DocConcept.document_id.in_(document_ids))
                                  .order_by(DocConcept.document_id, DocConcept.id)))

    def concept_catalog(self, user_id: str) -> list[dict]:
        """Every concept in the user's documents with a readable name (for the UI), page order. A concept
        shared by two PDFs of the same course is listed once, with all its pages."""
        docs = {d.id: d for d in self.documents(user_id)}
        with self.db.Session() as s:
            counts = dict(s.execute(select(QuizQuestion.concept_id, func.count())
                                    .where(QuizQuestion.document_id.in_(list(docs)))
                                    .group_by(QuizQuestion.concept_id)).all()) if docs else {}
        out: dict[str, dict] = {}
        for c in self.concepts(list(docs)):
            doc = docs[c.document_id]
            item = out.setdefault(c.concept_id, {"concept_id": c.concept_id, "name": c.name, "course": doc.course,
                                                 "documents": [], "n_questions": counts.get(c.concept_id, 0)})
            item["documents"].append({"document_id": doc.id, "document_title": doc.title,
                                      "pages": sorted(int(p) for p in c.pages)})
        return list(out.values())

    def generate_quiz(self, user_id: str, document_id: int, per_page: int = 2, pages: list[int] | None = None,
                      regenerate: bool = False) -> dict:
        doc = self.document(user_id, document_id)
        if self.question_counts([doc.id]).get(doc.id, 0) and not regenerate:
            return {"document_id": doc.id, "mode": "existing", "note": "already generated; regenerate=true to redo",
                    "concepts": self.concepts([doc.id]), "n_questions": self.question_counts([doc.id])[doc.id],
                    "rejected": []}
        others = [d.id for d in self.documents(user_id) if d.course == doc.course and d.id != doc.id]
        existing = list({c.concept_id: Concept(c.concept_id, c.name, list(c.pages))
                         for c in self.concepts(others)}.values())
        qb = build_quiz(doc.title, self._chunks(doc.id), doc.course, per_page=per_page,
                        pages=set(pages) if pages else None, existing=existing, client=self.client, cfg=self.llm_cfg)
        now = utcnow()
        with self.db.Session.begin() as s:
            qids = select(QuizQuestion.id).where(QuizQuestion.document_id == doc.id)
            s.execute(delete(QuizAttempt).where(QuizAttempt.question_id.in_(qids)))
            s.execute(delete(QuizQuestion).where(QuizQuestion.document_id == doc.id))
            s.execute(delete(DocConcept).where(DocConcept.document_id == doc.id))
            s.add_all([DocConcept(document_id=doc.id, concept_id=c.concept_id, name=c.name, pages=c.pages)
                       for c in qb.concepts])
            s.add_all([QuizQuestion(document_id=doc.id, page=q.page, concept_id=q.concept_id, kind=q.kind,
                                    question=q.question, options=q.options, answer_index=q.answer_index,
                                    answer=q.answer, explanation=q.explanation, lang=q.lang, source=q.source,
                                    created_at=now) for q in qb.questions])
        return {"document_id": doc.id, "mode": qb.mode, "note": qb.note, "concepts": self.concepts([doc.id]),
                "n_questions": len(qb.questions), "rejected": qb.rejected}

    def next_questions(self, user_id: str, n: int = 5, document_id: int | None = None,
                       at: datetime | None = None, concept_id: str | None = None) -> list[dict]:
        """The plan's review queue: concepts the forgetting model says are fading come first (lowest recall
        first, at most DAILY_REVIEW_CAP), then weak spots (low BKT mastery), then concepts never practised,
        then the rest. One question per concept per round; unanswered questions before repeats.
        concept_id: only that concept (a "2-minute review" of one fading topic)."""
        at = as_utc(at)
        docs = [d for d in self.documents(user_id) if document_id is None or d.id == document_id]
        if document_id is not None and not docs:
            raise NotFound(f"no document {document_id} for user {user_id!r}")
        doc_ids = [d.id for d in docs]
        q_filter = [QuizQuestion.document_id.in_(doc_ids)]
        if concept_id is not None:
            q_filter.append(QuizQuestion.concept_id == concept_id)
        with self.db.Session() as s:
            questions = list(s.scalars(select(QuizQuestion).where(*q_filter)
                                       .order_by(QuizQuestion.document_id, QuizQuestion.page, QuizQuestion.id)))
            attempts = s.execute(select(QuizAttempt.question_id, QuizAttempt.correct, QuizAttempt.timestamp)
                                 .where(QuizAttempt.user_id == user_id, QuizAttempt.timestamp <= at)).all()
        if not questions:
            return []
        titles = {d.id: d.title for d in docs}
        names = {c.concept_id: c.name for c in self.concepts(doc_ids)}
        events = self.study.user_events(user_id, at)
        recall = self.study.recall_table(user_id, at, events=events) if len(events) else None
        mastery = self.study.mastery_from_events(events, user_id).set_index("concept_id")["mastery"].to_dict() \
            if len(events) else {}
        p_recall = recall["p_recall"].to_dict() if recall is not None else {}
        due = set(recall.index[recall["due"]]) if recall is not None else set()

        concepts = list(dict.fromkeys(q.concept_id for q in questions))  # page order
        reviews = sorted((c for c in concepts if c in due), key=lambda c: p_recall[c])[:DAILY_REVIEW_CAP]
        weak = sorted((c for c in concepts if c in mastery and c not in reviews and mastery[c] < WEAK_MASTERY),
                      key=lambda c: mastery[c])
        # never practised: interleave the lectures (page order within each), not one PDF after another
        per_doc: dict[int, list[str]] = {}
        for q in questions:
            if q.concept_id not in mastery and q.concept_id not in per_doc.setdefault(q.document_id, []):
                per_doc[q.document_id].append(q.concept_id)
        new = list(dict.fromkeys(c for group in zip_longest(*per_doc.values()) for c in group if c is not None))
        rest = sorted((c for c in concepts if c not in set(reviews) | set(weak) | set(new)),
                      key=lambda c: p_recall.get(c, 1.0))
        reason = {c: f"review: {p_recall[c]:.0%} chance you still remember it" for c in reviews}
        reason |= {c: f"weak spot: mastery {mastery[c]:.0%}" for c in weak}
        reason |= {c: "new concept" for c in new}
        reason |= {c: "practice" if mastery.get(c, 0) < MASTERY_THRESHOLD else "keep it fresh" for c in rest}
        # the same reasons as a key the app turns into a sentence in the user's language
        kind = {c: "review" for c in reviews} | {c: "weak" for c in weak} | {c: "new" for c in new}
        kind |= {c: "practice" if mastery.get(c, 0) < MASTERY_THRESHOLD else "fresh" for c in rest}

        last: dict[int, tuple[bool, datetime]] = {}
        tries = Counter()
        for qid, correct, ts in attempts:
            tries[qid] += 1
            if qid not in last or ts > last[qid][1]:
                last[qid] = (correct, ts)
        by_concept: dict[str, list[QuizQuestion]] = {}
        for q in questions:
            recent_right = q.id in last and last[q.id][0] and at - last[q.id][1] < RECENT_CORRECT
            if not recent_right:
                by_concept.setdefault(q.concept_id, []).append(q)
        for qs in by_concept.values():  # never tried first, then wrong last time, then least recently tried
            qs.sort(key=lambda q: (tries[q.id] > 0, last.get(q.id, (False, at))[0],
                                   last.get(q.id, (False, datetime.min.replace(tzinfo=at.tzinfo)))[1], q.id))
        picked: list[dict] = []
        order = [c for c in reviews + weak + new + rest if by_concept.get(c)]
        while len(picked) < n and any(by_concept.get(c) for c in order):
            for c in order:
                if by_concept.get(c) and len(picked) < n:
                    q = by_concept[c].pop(0)
                    picked.append({"question_id": q.id, "document_id": q.document_id,
                                   "document_title": titles[q.document_id], "page": q.page, "concept_id": c,
                                   "concept_name": names.get(c, c), "kind": q.kind, "question": q.question,
                                   "options": list(q.options), "reason": reason[c], "reason_kind": kind[c],
                                   "p_recall": p_recall.get(c),
                                   "mastery": mastery.get(c)})
        return picked

    def question(self, user_id: str, question_id: int) -> tuple[QuizQuestion, Document]:
        with self.db.Session() as s:
            q = s.get(QuizQuestion, question_id)
            doc = s.get(Document, q.document_id) if q is not None else None
        if q is None or doc is None or doc.user_id != user_id:
            raise NotFound(f"no question {question_id} for user {user_id!r}")
        return q, doc

    def grade_answer(self, user_id: str, question_id: int, choice: int | None, answer: str | None
                     ) -> tuple[QuizQuestion, Document, Grade]:
        q, doc = self.question(user_id, question_id)
        if q.kind == "mcq" and choice is None and not answer:
            raise ValueError("multiple-choice question: send `choice` (0-3)")
        if q.kind == "short" and not (answer or "").strip():
            raise ValueError("short-answer question: send `answer`")
        page_text = next((c.text for c in self._chunks(doc.id) if c.page == q.page), "")
        g = grade(Question(q.page, q.concept_id, q.kind, q.question, list(q.options), q.answer_index, q.answer,
                           q.explanation, q.lang, q.source),
                  choice=choice, answer=answer, client=self.client if q.kind == "short" else None,
                  cfg=self.llm_cfg, page_text=page_text)
        return q, doc, g

    def record_attempt(self, user_id: str, question_id: int, event_id: int, correct: bool, ts: datetime) -> None:
        with self.db.Session.begin() as s:
            s.add(QuizAttempt(user_id=user_id, question_id=question_id, event_id=event_id, correct=correct,
                              timestamp=ts))
