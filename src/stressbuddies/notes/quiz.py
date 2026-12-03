"""M7 quiz generation: concepts and questions from lecture chunks, validation, and grading.

Every question carries a concept_id ("<course>:<slug>", e.g. "signals:region-of-convergence"). Answers go
to /log_answer under that concept, so the forgetting model and BKT track it like any other concept, and
classmates who upload the same course share concept ids (the item-difficulty features use that).

With Claude: one structured-output call lists the concepts, then one call per group of pages writes the
questions; concept_id is a JSON-schema enum of the listed concepts, so it can't be invented. Offline:
concepts = slide titles, and questions are made from patterns on the slides ("term: definition",
"x = formula", "f(t) ↔ F(s)"). Both pass the same validator.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
import zlib
from dataclasses import asdict, dataclass, field
from typing import Literal

from stressbuddies.notes.chunking import Chunk, is_navigation
from stressbuddies.notes.llm import LLMConfig, LLMUnavailable, parse, prompt
from stressbuddies.notes.text import CJK_RE, CJK_RUN_RE, approx_tokens, slug, tokens
from stressbuddies.persona.voice import system_prompt

_BULLET_CHARS = "•●○◦▪▫■□‣⁃∙·-–—*➢➤►▶✓ "
_NOT_A_TERM_RE = re.compile(r"^(e\.?g\.?|example|examples|rule \d+|step \d+|note|notation|assume|application|"
                            r"applications|例|範例|例子|注意|目標|缺點|優點|保證|結論)\b", re.I)


@dataclass
class Concept:
    concept_id: str
    name: str
    pages: list[int]


@dataclass
class Question:
    page: int
    concept_id: str
    kind: str  # mcq | short
    question: str
    options: list[str]
    answer_index: int | None
    answer: str
    explanation: str
    lang: str
    source: str  # claude | rules

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QuizBuild:
    concepts: list[Concept]
    questions: list[Question]
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (reason, question text)
    mode: str = "rules"
    note: str | None = None


def course_key(course: str | None) -> str:
    return slug(course or "", 40) if course and course.strip() else "general"


def concept_id(course: str, concept_slug: str) -> str:
    return f"{course}:{slug(concept_slug)}"[:128]


def is_quiz_page(chunk: Chunk) -> bool:
    """Pages worth questions: not the title, outline, summary or a page with almost no text."""
    if not chunk.text or is_navigation(chunk.heading, chunk.page, chunk.text):
        return False
    return approx_tokens(chunk.text) >= 15


def _bullets(text: str) -> list[str]:
    return [ln.strip(_BULLET_CHARS) for ln in text.split("\n")[1:] if len(ln.strip(_BULLET_CHARS)) > 3]


def _lang(chunk: Chunk) -> str:
    return "zh" if chunk.lang == "zh" else "en"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("−", "-").replace("–", "-")
    s = re.sub(r"[\s_`'\"“”‘’「」『』]", "", s)
    return s.rstrip(".。,，;；!！")


def _num(s: str) -> float | None:
    try:
        if "/" in s and re.fullmatch(r"-?\d+(\.\d+)?/\d+(\.\d+)?", s):
            a, b = s.split("/")
            return float(a) / float(b)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


# ------------------------------------------------------------------------------------------ validation
def gives_away(question: str, answer: str) -> bool:
    """The answer is written in the question: as a substring for longer answers, as a whole token for
    short ones ('p_i' in '(s − p_i)' gives it away; 'R1' in 'R10' does not)."""
    a = _norm(answer)
    if len(a) > 3:
        return a in _norm(question)
    token = answer.strip()
    return bool(token) and re.search(rf"(?<![\w]){re.escape(token)}(?![\w])", question) is not None


def validate(questions: list[Question], pages_ok: set[int], concepts_ok: set[str]) -> tuple[list[Question],
                                                                                             list[tuple[str, str]]]:
    kept, rejected, seen = [], [], set()
    for q in questions:
        reason = _problem(q, pages_ok, concepts_ok)
        key = _norm(q.question)
        if reason is None and key in seen:
            reason = "duplicate question"
        if reason:
            rejected.append((reason, q.question))
        else:
            seen.add(key)
            kept.append(q)
    return kept, rejected


def _problem(q: Question, pages_ok: set[int], concepts_ok: set[str]) -> str | None:
    if q.page not in pages_ok:
        return f"page {q.page} is not in this document"
    if q.concept_id not in concepts_ok:
        return f"unknown concept {q.concept_id!r}"
    if not q.question.strip() or len(q.question) > 600:
        return "empty or too long question"
    if q.kind == "mcq":
        opts = [o.strip() for o in q.options]
        if len(opts) != 4 or any(not o for o in opts):
            return "a multiple-choice question needs 4 non-empty options"
        normed = [_norm(o) for o in opts]
        if len(set(normed)) != 4:
            return "duplicate options"
        if q.answer and _norm(q.answer) in normed:
            q.answer_index = normed.index(_norm(q.answer))  # trust the answer text over the index
        if q.answer_index is None or not 0 <= q.answer_index < 4:
            return "the correct option is not marked"
        q.options, q.answer = opts, opts[q.answer_index]
    elif q.kind == "short":
        q.options, q.answer_index = [], None
        if not q.answer.strip() or len(q.answer) > 200:
            return "a short answer must be 1-200 characters"
        if gives_away(q.question, q.answer):
            return "the question gives the answer away"
    else:
        return f"unknown kind {q.kind!r}"
    return None


# -------------------------------------------------------------------------------------- offline (rules)
# slide titles that name no topic: "Definition" in lecture 6 and lecture 7 are different concepts
GENERIC_SLUGS = frozenset("""definition definitions property properties example examples introduction intro
motivation background overview review exercise exercises practice notes theorem theorems proof proofs
applications application method methods algorithm summary basics basic""".split())


def topic_slug(doc_title: str, chunks: list[Chunk]) -> str:
    """The lecture's topic from its title page ('Lecture 6: The Laplace Transform' -> 'laplace-transform')."""
    first = next((c for c in chunks if c.page == 1 and c.heading), None)
    s = slug(first.heading if first else doc_title)
    s = re.sub(r"^(lecture|lec|chapter|ch|week|unit|part)-?\d+-", "", s)
    s = re.sub(r"^\d+-", "", s)
    return re.sub(r"(^|-)the-", r"\1", s)


def concepts_from_headings(chunks: list[Chunk], course: str, topic: str = "") -> list[Concept]:
    out: dict[str, Concept] = {}
    for c in chunks:
        if not is_quiz_page(c):
            continue
        name = re.sub(r"\s*[(（]\s*\d+\s*[)）]\s*$", "", c.heading or "").strip() or c.text.split("\n")[0][:60]
        s = slug(name)
        if topic and s in GENERIC_SLUGS:
            s = f"{topic}-{s}"
        cid = concept_id(course, s)
        concept = out.setdefault(cid, Concept(cid, name, []))
        if c.page not in concept.pages:
            concept.pages.append(c.page)
    return list(out.values())


_DEF_RE = re.compile(r"^(?P<term>[^:：=↔]{2,60}?)\s*[:：]\s*(?P<def>.{6,})$")


_ZH_NOT_TERM = re.compile("[很不要會是的了能可就都也]")  # verbs / particles: a phrase, not a name


def _is_term(term: str) -> bool:
    words = len(re.findall(r"[A-Za-z]+", term))
    zh = len(CJK_RE.findall(term))
    return 0 < words + zh and words <= 5 and zh <= 10 and not _NOT_A_TERM_RE.match(term) and \
        not re.search(r"[=↔<>]", term) and not _ZH_NOT_TERM.search(term)


def _definitions(chunks: list[Chunk]) -> list[tuple[Chunk, str, str]]:
    out = []
    for c in chunks:
        for b in _bullets(c.text):
            m = _DEF_RE.match(b)
            if m and _is_term(m["term"].strip()):
                out.append((c, m["term"].strip(), m["def"].strip()))
    return out


def _strip_paren(s: str) -> str:
    """Drop a trailing note in brackets ('n / m（元素個數 / bucket 個數）', '(plus the initial voltage)') but
    keep math brackets ('1/(s + a)')."""
    m = re.search(r"\s*[（(]([^()（）]*)[)）]\s*$", s)
    if m and (CJK_RE.search(m.group(1)) or len(re.findall(r"[A-Za-z]{3,}", m.group(1))) >= 2):
        return s[:m.start()].strip()
    return s.strip()


_PROSE_RE = re.compile(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}")  # three real words in a row
# a spaced arrow starts a consequence ("s = 1 → unstable"); an unspaced one is math ("lim s→∞")
_FORMULA_END_RE = re.compile(r",\s|，|;\s|；|\s+[→⇒]\s| where | is | so | if | when |\s*(?=[（㐀-鿿])")
_FILLER_RE = re.compile(r"\b(the|a|an|of|to|for|from|and|or|with|is|are|that|this|output|input)\b", re.I)


def _formula_key(rhs: str) -> str | None:
    """The formula part of a right-hand side: 'σ + jω is a complex frequency' -> 'σ + jω'; None for prose."""
    key = _strip_paren(_FORMULA_END_RE.split(rhs, maxsplit=1)[0]).strip()
    if not 1 <= len(key) <= 40 or not re.search(r"[A-Za-z0-9]", key) or _PROSE_RE.search(key) \
            or _FILLER_RE.search(key):
        return None
    return key


def _formula_lhs_ok(lhs: str) -> bool:
    """The left side must name a quantity, not be a sentence: 'Closed-loop gain: v_O / v_I' is fine,
    'Assume x(t) = 0 for t < 0 and no impulses at t' is not."""
    tail = re.split(r"[:：]\s*", lhs)[-1]
    return len(lhs) <= 70 and len(re.findall(r"[A-Za-z]{2,}", tail)) <= 5 and \
        not re.search(r"e\.g\.|例如|^assume|^假設", tail, re.I)


TEMPLATES = {
    "mcq_def": {"en": "Which term matches this description?\n“{d}”", "zh": "哪一個名詞符合這個描述？\n「{d}」"},
    "term": {"en": "What is the term for: “{d}”?", "zh": "「{d}」指的是什麼？"},
    "explain": {"en": "Page {p}: {t}: {d}", "zh": "第 {p} 頁：{t}：{d}"},
    "explain_line": {"en": "Page {p}: {line}", "zh": "第 {p} 頁：{line}"},
}


def _rng(*key) -> random.Random:
    return random.Random(zlib.crc32("|".join(map(str, key)).encode("utf-8")))


def rule_questions(chunks: list[Chunk], concepts: list[Concept], per_page: int = 2) -> list[Question]:
    """Questions from patterns on the slides. Deterministic (seeded by page and text)."""
    page_concept = {p: c.concept_id for c in concepts for p in c.pages}
    defs = _definitions(chunks)
    terms = list(dict.fromkeys(t for _, t, _ in defs))
    meaning = {_norm(t): d for _, t, d in defs}
    out: list[Question] = []
    for c in chunks:
        if not is_quiz_page(c) or c.page not in page_concept:
            continue
        lang, cid, made = _lang(c), page_concept[c.page], []
        title = _strip_paren(c.heading) or c.heading
        # 1) multiple choice: which term matches this definition (distractors: other terms of the lecture)
        for chunk, term, d in defs:
            if chunk is not c or re.search(r"[=↔]", d):  # formulas are asked as short answers below
                continue
            # distractors: other terms of the lecture whose own definition is NOT close to this one
            # (搜尋 and 刪除 are both "平均 O(1)，最壞 O(n)": one can't be a wrong option for the other)
            others = [t for t in terms if _norm(t) != _norm(term) and _norm(t) not in _norm(d)
                      and _dice(meaning[_norm(t)], d) < 0.5]
            if len(others) < 3:
                break
            shown = re.sub(re.escape(term), "____", d, flags=re.I)
            options = [term, *_rng(c.page, term).sample(others, 3)]
            _rng(c.page, term, "order").shuffle(options)
            made.append(Question(c.page, cid, "mcq", TEMPLATES["mcq_def"][lang].format(d=shown), options,
                                 options.index(term), term,
                                 TEMPLATES["explain"][lang].format(p=c.page, t=term, d=d), lang, "rules"))
            break
        # 2) short answer: the right-hand side of a formula ("Closed-loop gain: v_O / v_I = −R2 / R1")
        for b in _bullets(c.text):
            for sep in (" = ", " ↔ "):
                if sep not in b:
                    continue
                lhs, rhs = b.rsplit(sep, 1)
                rhs_key = _formula_key(rhs)
                if rhs_key is None or not _formula_lhs_ok(lhs):
                    continue
                context = lhs if title.lower() in lhs.lower() else f"{title}: {lhs}"
                made.append(Question(c.page, cid, "short", f"{context}{sep.rstrip()} ?", [], None, rhs_key,
                                     TEMPLATES["explain_line"][lang].format(p=c.page, line=b), lang, "rules"))
                break
            if len(made) >= per_page:
                break
        # 3) short answer: name the term from its definition
        if len(made) < per_page:
            for chunk, term, d in defs:
                if chunk is c and not re.search(r"[=↔]", d) and not any(q.answer == term for q in made) \
                        and not any(_dice(meaning[_norm(t)], d) >= 0.5 for t in terms if _norm(t) != _norm(term)):
                    shown = re.sub(re.escape(term), "____", d, flags=re.I)
                    made.append(Question(c.page, cid, "short", TEMPLATES["term"][lang].format(d=shown), [],
                                         None, term, TEMPLATES["explain"][lang].format(p=c.page, t=term, d=d),
                                         lang, "rules"))
                    break
        out += made[:per_page]
    return out


# ------------------------------------------------------------------------------------------------ Claude
def _pages_block(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<page number="{c.page}">\n{c.text}\n</page>' for c in chunks)


def claude_concepts(client, cfg: LLMConfig, doc_title: str, chunks: list[Chunk], course: str,
                    existing: list[Concept] | None = None) -> list[Concept]:
    from pydantic import BaseModel

    class ConceptOut(BaseModel):
        slug: str
        name: str
        pages: list[int]

    class ConceptList(BaseModel):
        concepts: list[ConceptOut]

    known = "\n".join(f"- {c.concept_id.split(':', 1)[1]}: {c.name}" for c in existing or []) or "(none yet)"
    user = (f"Lecture: {doc_title}\n\nExisting concepts in this course (reuse a slug when it is the same concept):\n"
            f"{known}\n\nSlides:\n{_pages_block(chunks)}")
    out = parse(client, cfg, effort=cfg.quiz_effort, output_format=ConceptList, max_tokens=16000,
                system=prompt("quiz_concepts"), messages=[{"role": "user", "content": user}])
    pages_ok = {c.page for c in chunks}
    concepts: dict[str, Concept] = {}
    for c in out.concepts:
        pages = sorted({p for p in c.pages if p in pages_ok})
        if not pages or not c.name.strip():
            continue
        cid = concept_id(course, c.slug)
        if cid in concepts:
            concepts[cid].pages = sorted(set(concepts[cid].pages) | set(pages))
        else:
            concepts[cid] = Concept(cid, c.name.strip()[:200], pages)
    if not concepts:
        raise LLMUnavailable("Claude listed no usable concepts")
    return list(concepts.values())


def _page_groups(chunks: list[Chunk], max_pages: int = 6, max_tokens: int = 2500) -> list[list[Chunk]]:
    groups, cur, size = [], [], 0
    for c in chunks:
        if cur and (len({x.page for x in cur} | {c.page}) > max_pages or size + c.n_tokens > max_tokens):
            groups.append(cur)
            cur, size = [], 0
        cur.append(c)
        size += c.n_tokens
    return groups + ([cur] if cur else [])


def claude_questions(client, cfg: LLMConfig, doc_title: str, chunks: list[Chunk], concepts: list[Concept],
                     per_page: int) -> list[Question]:
    from pydantic import BaseModel, create_model

    ids = tuple(c.concept_id for c in concepts)
    question_model = create_model(
        "QuizQuestion", __base__=BaseModel, page=(int, ...), concept_id=(Literal[ids], ...),
        kind=(Literal["mcq", "short"], ...), question=(str, ...), options=(list[str], ...),
        answer_index=(int, ...), answer=(str, ...), explanation=(str, ...))
    batch_model = create_model("QuizQuestions", __base__=BaseModel, questions=(list[question_model], ...))
    concept_lines = "\n".join(f"- {c.concept_id}: {c.name} (pages {', '.join(map(str, c.pages))})" for c in concepts)
    user = (f"Lecture: {doc_title}\n\nConcepts:\n{concept_lines}\n\nWrite {per_page} question(s) per page for "
            f"these pages:\n\n{_pages_block(chunks)}")
    out = parse(client, cfg, effort=cfg.quiz_effort, output_format=batch_model, max_tokens=16000,
                system=prompt("quiz_questions"), messages=[{"role": "user", "content": user}])
    lang = {c.page: _lang(c) for c in chunks}
    return [Question(q.page, q.concept_id, q.kind, q.question.strip(), list(q.options),
                     q.answer_index if q.kind == "mcq" else None, q.answer.strip(), q.explanation.strip(),
                     lang.get(q.page, "en"), "claude") for q in out.questions]


def build_quiz(doc_title: str, chunks: list[Chunk], course: str, per_page: int = 2, pages: set[int] | None = None,
               existing: list[Concept] | None = None, client=None, cfg: LLMConfig | None = None) -> QuizBuild:
    cfg = cfg or LLMConfig()
    quiz_chunks = [c for c in chunks if is_quiz_page(c) and (pages is None or c.page in pages)]
    pages_ok = {c.page for c in quiz_chunks}
    note = None
    if client is not None and quiz_chunks:
        try:
            concepts = claude_concepts(client, cfg, doc_title, quiz_chunks, course, existing)
            questions: list[Question] = []
            for group in _page_groups(quiz_chunks):
                questions += claude_questions(client, cfg, doc_title, group, concepts, per_page)
            kept, rejected = validate(questions, pages_ok, {c.concept_id for c in concepts})
            if kept:
                return QuizBuild(concepts, kept, rejected, "claude")
            note = f"all {len(questions)} of Claude's questions failed validation; using rule-made questions"
        except LLMUnavailable as exc:
            note = f"rule-made questions: {exc}"
    concepts = concepts_from_headings(quiz_chunks, course, topic_slug(doc_title, chunks))
    kept, rejected = validate(rule_questions(quiz_chunks, concepts, per_page), pages_ok,
                              {c.concept_id for c in concepts})
    return QuizBuild(concepts, kept, rejected, "rules", note)


# ---------------------------------------------------------------------------------------------- grading
@dataclass
class Grade:
    correct: bool
    feedback: str
    graded_by: str  # choice | rules | claude


def _variants(answer: str) -> list[str]:
    """Accepted forms of a reference answer: as written, without a trailing (note), only its English
    part, only its 中文 part ('Time shift 時間平移' accepts 'time shift' and '時間平移')."""
    out = [answer, _strip_paren(answer)]
    latin = CJK_RUN_RE.sub(" ", answer).strip()
    zh = "".join(CJK_RUN_RE.findall(answer))
    if latin and zh:
        out += [latin, zh]
    return [v for v in dict.fromkeys(out) if v.strip()]


def _dice(a: str, b: str) -> float:
    ta, tb = tokens(a) or list(_norm(a)), tokens(b) or list(_norm(b))
    if not ta or not tb:
        return 0.0
    inter = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    return 2 * inter / (len(ta) + len(tb))


_MATH_RE = re.compile(r"[=+\-−*/^()\[\]{}|∫Σ√∞↔<>0-9]")


def grade_rules(q: Question, given: str) -> Grade:
    """Exact match after normalising (spaces, case, − vs -), equal numbers (0.5 = 1/2), or, for worded
    answers only, a close word overlap. Formulas never get partial credit: 'R2/R1' is not '1 + R2/R1'."""
    g = _norm(given)
    if not g:
        return Grade(False, "", "rules")
    for v in _variants(q.answer):
        nv = _norm(v)
        if g == nv:
            return Grade(True, "", "rules")
        a, b = _num(nv), _num(g)
        if a is not None and b is not None and math.isclose(a, b, rel_tol=0.01, abs_tol=1e-9):
            return Grade(True, "", "rules")
        if len(nv) > 4 and not _MATH_RE.search(v) and _dice(v, given) >= 0.7:
            return Grade(True, "", "rules")
    return Grade(False, "", "rules")


def grade_claude(client, cfg: LLMConfig, q: Question, given: str, page_text: str = "") -> Grade:
    from pydantic import BaseModel

    class GradeOut(BaseModel):
        correct: bool
        feedback: str

    user = (f"Question: {q.question}\nReference answer: {q.answer}\nWhy: {q.explanation}\n"
            + (f"Slide text:\n{page_text}\n" if page_text else "") + f"\nStudent's answer: {given}")
    out = parse(client, cfg, effort="low", output_format=GradeOut, max_tokens=4000,
                system=system_prompt(prompt("grade_short")), messages=[{"role": "user", "content": user}])
    return Grade(bool(out.correct), out.feedback.strip(), "claude")


def grade(q: Question, *, choice: int | None = None, answer: str | None = None, client=None,
          cfg: LLMConfig | None = None, page_text: str = "") -> Grade:
    if q.kind == "mcq":
        if choice is None and answer is not None:  # the option text instead of its index
            normed = [_norm(o) for o in q.options]
            choice = normed.index(_norm(answer)) if _norm(answer) in normed else -1
        return Grade(choice == q.answer_index, "", "choice")
    given = answer or ""
    exact = grade_rules(q, given)
    if exact.correct or client is None:
        return exact
    try:  # rules said "wrong": let Claude check for an equivalent answer the rules can't see
        return grade_claude(client, cfg or LLMConfig(), q, given, page_text)
    except LLMUnavailable:
        return exact
