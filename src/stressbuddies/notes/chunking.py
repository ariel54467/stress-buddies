"""Pages -> chunks for search. Slides are short, so a page is usually one chunk; long pages (dense notes,
textbook scans) are split into overlapping windows. A chunk never spans two pages, so every answer can
cite an exact page."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from stressbuddies.notes.pdf import Page
from stressbuddies.notes.text import approx_tokens, language, sentences

MAX_TOKENS = 380  # fits every embedding model we compare (MiniLM reads 128 tokens: see eval)
OVERLAP = 1  # sentences repeated at the start of the next window
# title, outline and summary slides mention every topic without explaining any of them
NAVIGATION_HEADING_RE = re.compile(
    r"^\s*(outline|agenda|contents?|overview|summary|recap|q\s*&\s*a|questions\s*\??$|thank|references?|"
    r"bibliography|大綱|目錄|目次|重點整理|總結|摘要|謝謝|參考)", re.I)
NAVIGATION_PENALTY = 0.05  # cosine similarity taken off navigation pages when ranking (scripts/eval_retrieval.py)


def is_navigation(heading: str, page: int, text: str) -> bool:
    """Title / outline / summary page: searchable, but ranked after a content page that matches about as well."""
    if NAVIGATION_HEADING_RE.match(heading or ""):
        return True
    return page == 1 and approx_tokens(text) < 60 and text.count("\n") <= 3


@dataclass
class Chunk:
    index: int  # position in the document
    page: int
    heading: str
    text: str
    lang: str
    n_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def _windows(units: list[str], max_tokens: int, overlap: int) -> list[list[str]]:
    out, cur, size = [], [], 0
    for u in units:
        n = approx_tokens(u)
        if cur and size + n > max_tokens:
            out.append(cur)
            cur = cur[-overlap:] if overlap else []
            size = sum(approx_tokens(x) for x in cur)
        cur.append(u)
        size += n
    if cur:
        out.append(cur)
    return out


def chunk_pages(pages: list[Page], max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        if not page.text:
            continue
        if approx_tokens(page.text) <= max_tokens:
            parts = [page.text]
        else:
            body = page.text
            if page.heading and body.startswith(page.heading):
                body = body[len(page.heading):].lstrip("\n")
            parts = []
            for i, w in enumerate(_windows(sentences(body), max_tokens, overlap)):
                text = "\n".join(w)
                parts.append(text if i == 0 and not page.heading else f"{page.heading}\n{text}".strip())
        for text in parts:
            chunks.append(Chunk(index=len(chunks), page=page.number, heading=page.heading, text=text,
                                lang=language(text), n_tokens=approx_tokens(text)))
    return chunks


def embedding_text(chunk_text: str, doc_title: str) -> str:
    """What gets embedded: the document title as context + the chunk (which starts with its heading).
    A slide that only says 'Properties (2)' then still carries 'Signals and Systems · Lecture 6'."""
    return f"{doc_title}\n{chunk_text}" if doc_title else chunk_text
