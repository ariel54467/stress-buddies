"""PDF -> clean page texts with PyMuPDF.

For each page: the text in reading order, the slide title (the biggest font near the top), the language,
and whether the page needs OCR (no extractable text but images/drawings: a scanned page or a figure).
Footers and headers that repeat on most pages ("Signals and Systems · Lecture 6", page numbers) are
removed so they don't pollute search and quizzes.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from stressbuddies.notes.text import CJK_RE, language, normalize

MAX_PAGES = 600


@dataclass
class Page:
    number: int  # 1-based, as printed in citations
    text: str  # clean text, one line per visual line; includes the title
    heading: str  # slide title ('' if none)
    lang: str  # en / zh / mixed / none
    needs_ocr: bool = False  # no text, but there is an image or drawing on the page

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParsedPdf:
    title: str
    pages: list[Page]
    warnings: list[str] = field(default_factory=list)

    @property
    def pages_without_text(self) -> list[int]:
        return [p.number for p in self.pages if not p.text]


class PdfError(ValueError):
    """The file is not a usable PDF (not a PDF, encrypted, empty)."""


_BULLET_RE = re.compile(r"^\s*([•●○◦▪▫■□‣⁃∙·\-–—*➢➤►▶✓]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s")
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})


def _join(a: str, b: str) -> str:
    """Join a wrapped line: no space between Chinese characters, one space otherwise."""
    if a.endswith("-") and b[:1].islower():  # hyphenated word split over two lines
        return a[:-1] + b
    if CJK_RE.match(a[-1:]) and CJK_RE.match(b[:1]):
        return a + b
    return f"{a} {b}"


def _lines(page) -> list[tuple[float, float, str]]:
    """(font size, y position, text) per paragraph or bullet, in reading order. Lines that only wrap
    (same block, same font size, no bullet marker) are joined back together."""
    out: list[tuple[float, float, str]] = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        prev_in_block = False
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip().translate(_LIGATURES)
            size = max(round(s["size"], 1) for s in spans)
            if prev_in_block and abs(out[-1][0] - size) <= 0.6 and not _BULLET_RE.match(text):
                s0, y0, t0 = out[-1]
                out[-1] = (s0, y0, _join(t0, text))
            else:
                out.append((size, line["bbox"][1], text))
            prev_in_block = True
    return out


def _garbled(text: str) -> bool:
    """Text from fonts without a Unicode map comes out as private-use or replacement characters."""
    if not text:
        return False
    bad = sum(1 for ch in text if ch == "�" or "" <= ch <= "")
    return bad / len(text) > 0.1


def _heading(lines: list[tuple[float, float, str]], page_height: float) -> str:
    """The slide title: lines with the largest font in the top 40% of the page, if that font is clearly
    bigger than the body text; otherwise a short first line."""
    if not lines:
        return ""
    sizes = sorted(s for s, _, _ in lines)
    body = sizes[len(sizes) // 2]
    top = [(s, y, t) for s, y, t in lines if y < 0.4 * page_height]
    if top:
        biggest = max(s for s, _, _ in top)
        if biggest >= 1.15 * body or len(lines) == 1:
            return " ".join(t for s, _, t in top if s >= biggest - 0.5)[:200]
    first = lines[0][2]
    return first if len(first) <= 80 else ""


def _boilerplate(pages_lines: list[list[tuple[float, float, str]]]) -> set[str]:
    """Lines (digits ignored) that repeat on at least half of the pages (min. 3): headers / footers."""
    if len(pages_lines) < 3:
        return set()
    counts = Counter()
    for lines in pages_lines:
        counts.update({re.sub(r"\d+", "#", t) for _, _, t in lines})
    need = max(3, len(pages_lines) // 2)
    return {k for k, n in counts.items() if n >= need}


def _is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"(p\.?|page|第)?\s*\d{1,4}\s*(/\s*\d{1,4}|頁)?", text.strip(), re.I))


def parse_pdf(source: str | Path | bytes, filename: str | None = None) -> ParsedPdf:
    import pymupdf

    try:
        doc = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, bytes) else pymupdf.open(source)
    except Exception as exc:  # pymupdf raises its own FileDataError etc.
        raise PdfError(f"not a readable PDF: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise PdfError("the PDF is password-protected")
        if doc.page_count == 0:
            raise PdfError("the PDF has no pages")
        if doc.page_count > MAX_PAGES:
            raise PdfError(f"the PDF has {doc.page_count} pages (max {MAX_PAGES})")
        raw = []
        for page in doc:
            lines = _lines(page)
            has_visual = bool(page.get_images()) or bool(page.get_drawings())
            raw.append((page.number + 1, page.rect.height, lines, has_visual))
        meta_title = (doc.metadata or {}).get("title") or ""

    repeated = _boilerplate([lines for _, _, lines, _ in raw])
    if repeated and all(re.sub(r"\d+", "#", t) in repeated for _, _, lines, _ in raw for _, _, t in lines):
        # every line repeats (a deck whose pages all say the same thing): dropping "headers and footers"
        # would leave nothing, and the PDF would be reported as a scan; keep the text instead
        repeated = set()
    pages, warnings = [], []
    for number, height, lines, has_visual in raw:
        kept = [(s, y, t) for s, y, t in lines
                if re.sub(r"\d+", "#", t) not in repeated and not _is_page_number(t)]
        text = normalize("\n".join(t for _, _, t in kept))
        if _garbled(text):
            warnings.append(f"page {number}: text could not be decoded (unusual font); treated as no text")
            text = ""
        heading = normalize(_heading(kept, height)).replace("\n", " ") if text else ""
        pages.append(Page(number=number, text=text, heading=heading, lang=language(text),
                          needs_ocr=not text and has_visual))
    empty = [p.number for p in pages if not p.text]
    if empty:
        scanned = [p.number for p in pages if p.needs_ocr]
        warnings.append(f"{len(empty)} page(s) without text: {_ranges(empty)}"
                        + (f" (figures or scans, would need OCR: {_ranges(scanned)})" if scanned else ""))
    if len(empty) == len(pages):
        raise PdfError("no text found in the PDF (a scan? OCR is not supported yet)")
    title = meta_title.strip() or (Path(filename).stem if filename else "") or pages[0].heading or "Untitled"
    return ParsedPdf(title=title, pages=pages, warnings=warnings)


def _ranges(nums: list[int]) -> str:
    """[1, 2, 3, 7] -> '1-3, 7'."""
    out, start = [], None
    for i, n in enumerate(nums):
        if start is None:
            start = n
        if i + 1 == len(nums) or nums[i + 1] != n + 1:
            out.append(str(start) if start == n else f"{start}-{n}")
            start = None
    return ", ".join(out)
