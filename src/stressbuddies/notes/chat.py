"""RAG chat: answer a question from the retrieved pages and cite the page(s) used.

With Claude: the pages go in as `search_result` blocks with citations enabled, so every cited sentence
comes back with the exact page it used (the API returns the cited block; we never trust page numbers
written in the text). Offline: the closest lines from the closest pages are quoted, with their pages.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

from stressbuddies.notes.chunking import is_navigation
from stressbuddies.notes.llm import LLMConfig, LLMRefused, LLMUnavailable, create, prompt
from stressbuddies.notes.text import tokens
from stressbuddies.persona.voice import resolve_lang, say, system_prompt

MAX_HISTORY_TURNS = 6
# "Is this in my notes?": the best page's similarity must reach the calibrated threshold, OR come within
# KEYWORD_MARGIN of it while containing at least KEYWORD_SHARE of the question's own words
# ("What is a virtual short?" scores 0.47 < 0.54, but page 4 literally says "virtual short").
KEYWORD_MARGIN = 0.1
KEYWORD_SHARE = 0.5


@dataclass
class Passage:
    document_id: int
    document_title: str
    page: int
    heading: str
    text: str
    similarity: float  # embedding cosine similarity to the question
    chunk_id: int | None = None


@dataclass
class Citation:
    n: int  # the [n] marker in the answer
    document_id: int
    document_title: str
    page: int
    quote: str


@dataclass
class ChatAnswer:
    answer: str
    citations: list[Citation]
    grounded: bool  # the answer cites the notes
    in_notes: bool  # search found a page that looks relevant
    mode: str  # claude | offline
    language: str
    note: str | None = None  # why it is offline, if Claude failed
    passages: list[Passage] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passages"] = [{k: p[k] for k in ("document_id", "page", "similarity")} for p in d["passages"]]
        return d


def keyword_share(question: str, text: str) -> float:
    q = set(tokens(question))
    return len(q & set(tokens(text))) / len(q) if q else 0.0


def in_notes(question: str, passages: list[Passage], min_similarity: float) -> bool:
    if not passages:
        return False
    best = max(passages, key=lambda p: p.similarity)  # what the threshold was calibrated on
    if best.similarity >= min_similarity:
        return True
    return best.similarity >= min_similarity - KEYWORD_MARGIN and keyword_share(question, best.text) >= KEYWORD_SHARE


def _reply_lang(question: str, choice: str | None = "auto") -> str:
    """en / zh / mixed: the user's language setting, or (auto) how the question is written.
    The buddy's own lines are in persona/lines.toml."""
    return resolve_lang(choice, question)


def _pages_str(passages: list[Passage]) -> str:
    seen = []
    for p in passages:
        label = f"p. {p.page}" + (f" ({p.document_title})" if len({x.document_id for x in passages}) > 1 else "")
        if label not in seen:
            seen.append(label)
    return ", ".join(seen[:3])


class _Citations:
    """Numbers each (document, page) once, in order of first use."""

    def __init__(self):
        self.items: list[Citation] = []
        self._num: dict[tuple[int, int], int] = {}

    def add(self, p: Passage, quote: str) -> int:
        key = (p.document_id, p.page)
        if key not in self._num:
            self._num[key] = len(self.items) + 1
            self.items.append(Citation(self._num[key], p.document_id, p.document_title, p.page, quote.strip()))
        return self._num[key]


# --------------------------------------------------------------------------------------------- offline
def extractive_answer(question: str, passages: list[Passage], min_similarity: float, note: str | None = None,
                      max_lines: int = 3, lang_choice: str | None = "auto") -> ChatAnswer:
    lang = _reply_lang(question, lang_choice)
    if not in_notes(question, passages, min_similarity):
        msg = say("chat.not_found", lang)
        if passages:
            msg += " " + say("chat.maybe", lang, pages=_pages_str(passages))
        return ChatAnswer(msg, [], grounded=False, in_notes=False, mode="offline", language=lang, note=note,
                          passages=passages)
    # quote content pages: an outline or summary slide names the topic but never explains it
    floor = min(min_similarity, max(p.similarity for p in passages))  # incl. a page let in by keywords
    relevant = [p for p in passages if p.similarity >= floor]
    content = [p for p in relevant if not is_navigation(p.heading, p.page, p.text)]
    top = (content or relevant)[:2] or passages[:1]
    # candidate lines: the bullets of the closest pages (line 0 is the slide title)
    lines = [(pi, i, ln.lstrip("•●○◦▪-–* ").strip()) for pi, p in enumerate(top)
             for i, ln in enumerate(p.text.split("\n")[1:]) if len(ln.strip()) > 3]
    if not lines:
        lines = [(0, 0, top[0].text.replace("\n", " "))]
    q = set(tokens(question))
    df = Counter(t for *_, ln in lines for t in set(tokens(ln)))
    scored = [(sum(math.log(1 + len(lines) / df[t]) for t in q & set(tokens(ln))), pi, i, ln) for pi, i, ln in lines]
    if max(s for s, *_ in scored) > 0:
        best = sorted([x for x in scored if x[0] > 0], key=lambda x: (-x[0], x[1], x[2]))[:max_lines]
    else:  # no shared words (e.g. a 中文 question on English slides): the closest page's first lines
        best = [x for x in scored if x[1] == 0][:max_lines]
    best = sorted(best, key=lambda x: (x[1], x[2]))  # keep the slide's own order
    cites = _Citations()
    out = [say("chat.offline_intro", lang)]
    for _, pi, _, ln in best:
        n = cites.add(top[pi], ln)
        out.append(f"• {ln} [{n}]")
    return ChatAnswer("\n".join(out), cites.items, grounded=True, in_notes=True, mode="offline", language=lang,
                      note=note, passages=passages)


# ---------------------------------------------------------------------------------------------- Claude
def search_result_blocks(passages: list[Passage]) -> list[dict]:
    """One search result per page; each line is its own text block so citations point at exact lines."""
    blocks = []
    for p in passages:
        lines = [ln for ln in p.text.split("\n") if ln.strip()] or [p.text or "(empty page)"]
        blocks.append({"type": "search_result", "source": f"notes://document/{p.document_id}/page/{p.page}",
                       "title": f"{p.document_title} · p. {p.page}",
                       "content": [{"type": "text", "text": ln} for ln in lines],
                       "citations": {"enabled": True}})
    return blocks


def claude_answer(client, cfg: LLMConfig, question: str, passages: list[Passage], min_similarity: float,
                  history: list[dict] | None = None, max_tokens: int = 4000,
                  lang_choice: str | None = "auto") -> ChatAnswer:
    """Raises LLMUnavailable if Claude can't be used (the caller then answers offline).
    System prompt = the buddy persona (persona/persona.md) + the notes-chat rules (prompts/chat_system.md)."""
    lang = _reply_lang(question, lang_choice)
    found = in_notes(question, passages, min_similarity)
    messages = [{"role": t["role"], "content": str(t["content"])} for t in (history or [])[-MAX_HISTORY_TURNS:]
                if t.get("role") in ("user", "assistant") and str(t.get("content", "")).strip()]
    while messages and messages[0]["role"] != "user":  # the conversation must start with the student
        messages.pop(0)
    content: list[dict] = search_result_blocks(passages)
    if not found:
        content.append({"type": "text", "text": "(Search note: none of these pages looked like a close match.)"})
    content.append({"type": "text", "text": question})
    messages.append({"role": "user", "content": content})
    response = create(client, cfg, effort=cfg.chat_effort, max_tokens=max_tokens,
                      system=system_prompt(prompt("chat_system"), lang_choice), messages=messages)
    cites = _Citations()
    parts: list[str] = []
    for block in response.content:
        if block.type != "text":
            continue  # thinking / fallback blocks
        marks = []
        for c in block.citations or []:
            if getattr(c, "type", None) != "search_result_location":
                continue
            if 0 <= c.search_result_index < len(passages):
                n = cites.add(passages[c.search_result_index], c.cited_text)
                if n not in marks:
                    marks.append(n)
        parts.append(block.text + "".join(f" [{n}]" for n in marks))
    text = "".join(parts).strip()
    if not text:
        raise LLMUnavailable("Claude returned an empty answer")
    return ChatAnswer(text, cites.items, grounded=bool(cites.items), in_notes=found, mode="claude",
                      language=lang, passages=passages)


def answer_question(question: str, passages: list[Passage], min_similarity: float, client=None,
                    cfg: LLMConfig | None = None, history: list[dict] | None = None,
                    lang_choice: str | None = "auto") -> ChatAnswer:
    """Claude if a client is given, else (or if Claude fails) the offline extractive answer.
    lang_choice: auto (answer in the question's language) | en | zh | mixed."""
    cfg = cfg or LLMConfig()
    if client is not None:
        try:
            return claude_answer(client, cfg, question, passages, min_similarity, history, lang_choice=lang_choice)
        except LLMRefused as exc:
            lang = _reply_lang(question, lang_choice)
            return ChatAnswer(say("chat.refused", lang), [], grounded=False, in_notes=False, mode="claude",
                              language=lang, note=str(exc), passages=passages)
        except LLMUnavailable as exc:
            return extractive_answer(question, passages, min_similarity, note=f"offline answer: {exc}",
                                     lang_choice=lang_choice)
    return extractive_answer(question, passages, min_similarity, lang_choice=lang_choice)
