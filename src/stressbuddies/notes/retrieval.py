"""Search over chunks: keyword (BM25), meaning (dense embeddings) and both fused (reciprocal rank fusion).

BM25 is great at exact terms ("CMRR", "Rabin-Karp") but cannot match a 中文 question to an English slide;
embeddings match meaning across languages but sometimes miss a rare exact term. RRF adds 1/(k + rank)
from each list, so a chunk ranked high by either one rises (Cormack et al. 2009, k = 60).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from stressbuddies.notes.text import tokens

RRF_K = 60


class BM25:
    """Okapi BM25 (k1 = 1.2, b = 0.75) over pre-tokenised documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avg = float(self.len.mean()) if len(docs) and self.len.mean() > 0 else 1.0
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([d.get(t, 0) for d in self.tf], dtype=np.float64)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


def ranks(scores: np.ndarray) -> np.ndarray:
    """1 = best. Ties keep the original order."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.int64)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def rrf(*score_lists: np.ndarray, k: int = RRF_K) -> np.ndarray:
    return sum(1.0 / (k + ranks(s)) for s in score_lists)


@dataclass
class Hit:
    index: int  # position in the index's chunk list
    score: float  # fused score used for ranking
    similarity: float  # cosine similarity of the embeddings (comparable across queries: used for "in my notes?")


class SearchIndex:
    """In-memory index over a list of chunk texts + their embeddings (one user's notes)."""

    def __init__(self, texts: list[str], embeddings: np.ndarray, mode: str = "hybrid"):
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(mode)
        self.mode = mode
        self.emb = np.asarray(embeddings, dtype=np.float32)
        self.bm25 = BM25([tokens(t) for t in texts]) if mode != "dense" else None

    def __len__(self) -> int:
        return len(self.emb)

    def search(self, query: str, query_vec: np.ndarray | None, k: int = 5) -> list[Hit]:
        if not len(self.emb):
            return []
        sim = self.emb @ query_vec if query_vec is not None else np.zeros(len(self.emb))
        if self.mode == "dense":
            score = sim
        elif self.mode == "bm25":
            score = self.bm25.scores(tokens(query))
        else:
            score = rrf(sim, self.bm25.scores(tokens(query)))
        order = np.argsort(-score, kind="stable")[:k]
        return [Hit(int(i), float(score[i]), float(sim[i])) for i in order]


# ----------------------------------------------------------------------------------------- metrics
def hit_rank(ranked_keys: list, gold: set) -> int | None:
    """1-based rank of the first relevant result, None if not retrieved."""
    for i, key in enumerate(ranked_keys, start=1):
        if key in gold:
            return i
    return None


def summarize_ranks(found: list[int | None], ks=(1, 3, 5)) -> dict[str, float]:
    n = len(found)
    out = {f"recall@{k}": sum(1 for r in found if r is not None and r <= k) / n for k in ks}
    out["mrr@10"] = sum(1 / r for r in found if r is not None and r <= 10) / n
    return out
