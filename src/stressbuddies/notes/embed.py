"""Sentence embeddings for search, from Hugging Face encoders (plain `transformers`, pooling done here).

Candidates compared in scripts/eval_retrieval.py (all multilingual, so a 中文 question can find an English
slide and the other way round):

    minilm      paraphrase-multilingual-MiniLM-L12-v2   118M  384-d  mean pooling (same encoder as the mood model)
    e5-small    intfloat/multilingual-e5-small          118M  384-d  mean, "query: " / "passage: " prefixes
    e5-base     intfloat/multilingual-e5-base           278M  768-d  mean, same prefixes
    bge-m3      BAAI/bge-m3                             568M 1024-d  CLS token
    qwen3-0.6b  Qwen/Qwen3-Embedding-0.6B               596M 1024-d  last token, instruction before the query

plus `hashing`: no model at all, hashed keyword features. It needs no download and is used by the fast
tests and as the last-resort fallback; it cannot match across languages.
"""

from __future__ import annotations

import threading
import zlib
from dataclasses import dataclass

import numpy as np

from stressbuddies.hf import HF_LOAD_LOCK
from stressbuddies.notes.text import tokens


@dataclass(frozen=True)
class EmbedderSpec:
    key: str
    hf_id: str
    pooling: str  # mean | cls | last
    dim: int
    query_prefix: str = ""
    passage_prefix: str = ""
    max_len: int = 512
    params_m: int = 0  # millions of parameters (for the results table)


QWEN_TASK = "Given a student's question, retrieve the lecture slide that answers it"
EMBEDDERS: dict[str, EmbedderSpec] = {
    "minilm": EmbedderSpec("minilm", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "mean", 384,
                           max_len=128, params_m=118),
    "e5-small": EmbedderSpec("e5-small", "intfloat/multilingual-e5-small", "mean", 384,
                             "query: ", "passage: ", params_m=118),
    "e5-base": EmbedderSpec("e5-base", "intfloat/multilingual-e5-base", "mean", 768,
                            "query: ", "passage: ", params_m=278),
    "bge-m3": EmbedderSpec("bge-m3", "BAAI/bge-m3", "cls", 1024, max_len=1024, params_m=568),
    "qwen3-0.6b": EmbedderSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", "last", 1024,
                               f"Instruct: {QWEN_TASK}\nQuery:", max_len=1024, params_m=596),
}


class HashingEmbedder:
    """Signed feature hashing of search tokens (English words + Chinese character pairs), log term
    frequency, L2-normalised. Deterministic across processes (crc32, not Python's salted hash())."""

    key = "hashing"
    dim = 1024

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            counts: dict[int, float] = {}
            for tok in tokens(t):
                h = zlib.crc32(tok.encode("utf-8"))
                j, sign = h % self.dim, 1.0 if (h >> 16) & 1 else -1.0
                counts[j] = counts.get(j, 0.0) + sign
            for j, v in counts.items():
                out[i, j] = np.sign(v) * np.log1p(abs(v))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)


class TransformerEmbedder:
    def __init__(self, spec: EmbedderSpec, device: str = "cpu", batch_size: int = 16):
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.spec, self.key, self.dim, self.device, self.batch_size = spec, spec.key, spec.dim, device, batch_size
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        with HF_LOAD_LOCK:  # see stressbuddies/hf.py: concurrent loads mix up dtypes
            from transformers import AutoModel, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(spec.hf_id)
            self.model = AutoModel.from_pretrained(spec.hf_id, dtype=dtype).to(device=device, dtype=dtype).eval()
        if spec.pooling == "last":
            self.tok.padding_side = "left"  # the last position is then the last real token for every row
        # last-token models pool the end-of-text token; Qwen3-Embedding's tokenizer appends it itself
        # (<|endoftext|>), so only add one if the tokenizer ends with an ordinary token
        probe = self.tok("probe")["input_ids"]
        self._add_eos = spec.pooling == "last" and self.tok.eos_token is not None and \
            probe[-1] not in set(self.tok.all_special_ids)

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        import torch

        texts = [prefix + t for t in texts]
        if self._add_eos:
            texts = [t + self.tok.eos_token for t in texts]
        out = np.zeros((len(texts), self.dim), np.float32)
        order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths together: less padding
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                batch = self.tok([texts[j] for j in idx], padding=True, truncation=True,
                                 max_length=self.spec.max_len, return_tensors="pt").to(self.device)
                hidden = self.model(**batch).last_hidden_state
                if self.spec.pooling == "mean":
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                elif self.spec.pooling == "cls":
                    emb = hidden[:, 0]
                else:
                    emb = hidden[:, -1]
                emb = torch.nn.functional.normalize(emb.float(), dim=-1)
                out[idx] = emb.cpu().numpy()
        return out

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.spec.query_prefix)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.spec.passage_prefix)


_CACHE: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


def load_embedder(key: str, device: str = "cpu"):
    """Embedder by key (cached per process: loading a transformer takes a few seconds)."""
    with _LOCK:
        if (key, device) not in _CACHE:
            if key == "hashing":
                _CACHE[(key, device)] = HashingEmbedder()
            elif key in EMBEDDERS:
                _CACHE[(key, device)] = TransformerEmbedder(EMBEDDERS[key], device=device)
            else:
                raise KeyError(f"unknown embedder {key!r}; choose from {['hashing', *EMBEDDERS]}")
        return _CACHE[(key, device)]


def is_downloaded(key: str) -> bool:
    """True if the model's files are in the local Hugging Face cache (no download needed)."""
    if key == "hashing":
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        return False
    path = try_to_load_from_cache(EMBEDDERS[key].hf_id, "config.json")
    return isinstance(path, str)
