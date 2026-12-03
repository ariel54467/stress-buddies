"""Text helpers for English, 中文 and mixed lecture notes: language detection, clean-up, tokens for keyword
search (words for English, character pairs for Chinese) and a rough token count."""

from __future__ import annotations

import re
import unicodedata

# CJK ideographs (+ extension A, compatibility), kana, hangul
CJK = r"㐀-䶿一-鿿豈-﫿぀-ヿ가-힯"
CJK_RE = re.compile(f"[{CJK}]")
CJK_RUN_RE = re.compile(f"[{CJK}]+")
WORD_RE = re.compile(r"[a-z0-9]+(?:['_][a-z0-9]+)*")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
# a line break inside Chinese text is just layout, not a space
_CJK_BREAK_RE = re.compile(f"(?<=[{CJK}，、：；（])\\s*\\n\\s*(?=[{CJK}（])")
_SPACES_RE = re.compile(r"[ \t 　]+")

STOPWORDS = frozenset("""
a an the of to in on for and or is are was were be been do does did what which who whom how why when where
can could should would will i you we it its this that these those my your with as at by from if then than so
there their about into me get got use used using one ones s t
""".split())
# question words and particles that say nothing about the topic (as character pairs)
ZH_STOP_PAIRS = frozenset(["什麼", "麼是", "是什", "怎麼", "麼樣", "為什", "如何", "哪些", "多少", "的是", "是哪",
                           "有什", "麼意", "意思", "要怎", "會怎", "請問", "一下", "可以", "什么", "怎么", "为什"])


def normalize(text: str) -> str:
    """Unify whitespace and join Chinese lines broken by layout. Punctuation stays as written (，。 are
    kept for display); search tokens and the embedding models apply NFKC themselves."""
    text = text.replace("\r", "").replace("​", "")
    text = _CJK_BREAK_RE.sub("", text)
    lines = (_SPACES_RE.sub(" ", ln).strip() for ln in text.split("\n"))
    return "\n".join(ln for ln in lines if ln)


def cjk_count(text: str) -> int:
    return len(CJK_RE.findall(text))


def language(text: str) -> str:
    """'en', 'zh', 'mixed' or 'none'. Counts Chinese characters against English words (a word ~ a character
    pair), so '什麼是 virtual short？' is mixed and '收斂區是什麼？' is zh."""
    zh = cjk_count(text)
    en = len(LATIN_WORD_RE.findall(text)) * 2
    if zh == 0 and en == 0:
        return "none"
    share = zh / (zh + en)
    return "zh" if share >= 0.85 else "en" if share <= 0.15 else "mixed"


def _stem(word: str) -> str:
    """Tiny English stemmer: plural -s / -es / -ies only (poles -> pole, properties -> property)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Keyword-search tokens: lower-cased stemmed English words without stopwords + overlapping character
    pairs for Chinese runs (the standard trick for Chinese search without a word segmenter)."""
    text = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    pos = 0
    for m in CJK_RUN_RE.finditer(text):
        out += [_stem(w) for w in WORD_RE.findall(text[pos:m.start()]) if w not in STOPWORDS]
        run = m.group()
        if len(run) == 1:
            out.append(run)
        else:
            out += [p for p in (run[i:i + 2] for i in range(len(run) - 1)) if p not in ZH_STOP_PAIRS]
        pos = m.end()
    out += [_stem(w) for w in WORD_RE.findall(text[pos:]) if w not in STOPWORDS]
    return out


def approx_tokens(text: str) -> int:
    """Rough sub-word token count for multilingual models: ~1 per Chinese character, ~1.3 per English word,
    ~0.5 per other symbol (formulas)."""
    zh = cjk_count(text)
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    other = len(re.findall(rf"[^\sA-Za-z0-9{CJK}]", text))
    return int(zh + 1.3 * words + 0.5 * other) + 1


_SENTENCE_END_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(])|(?<=[。！？；])")


def sentences(text: str) -> list[str]:
    """Split into lines (slide bullets) and then sentences (. ! ? ; and 。！？；)."""
    out = []
    for line in text.split("\n"):
        out += [s.strip() for s in _SENTENCE_END_RE.split(line) if s and s.strip()]
    return out


def slug(text: str, max_len: int = 60) -> str:
    """'Region of Convergence (ROC) 收斂區' -> 'region-of-convergence-roc'. Uses the English words when
    there are any, else the Chinese text itself ('負載因子')."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\(\s*\d+\s*\)|（\s*\d+\s*）", " ", text)  # 'Properties (1)' and '(2)' -> one concept
    first_zh = CJK_RE.search(text)
    if first_zh and re.search(r"[a-z0-9]", text[:first_zh.start()]):
        text = text[:first_zh.start()]  # 'Same X(s), different ROC 同一個 X(s)，不同的 ROC' -> the English half
    words = re.findall(r"[a-z0-9]+", text)
    if words:
        s = "-".join(words)
    else:
        s = "".join(CJK_RUN_RE.findall(text))
    return s[:max_len].strip("-") or "concept"
