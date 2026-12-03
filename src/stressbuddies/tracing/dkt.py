"""Deep Knowledge Tracing (Piech et al., NeurIPS 2015) in PyTorch.

An LSTM reads a student's answers one at a time - each input means "concept c, right/wrong" - and
after every step outputs, for EVERY concept, the probability that the next answer on it is right.
That output vector doubles as a live mastery estimate for all concepts at once.

Long histories are cut into windows of `max_len` + 1 answers that overlap by one step, so every
answer except a student's very first one is predicted exactly once (same rows as BKT/PFA are scored on).

use_response_time=True also feeds how long each PAST answer took (log seconds, standardised, plus a
"missing" flag) - the event log stores response_time, so this works on our own data too.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


class DKTNet(nn.Module):
    def __init__(self, n_concepts: int, emb_dim: int = 64, hidden: int = 128, dropout: float = 0.2,
                 use_rt: bool = False):
        super().__init__()
        self.n_concepts = n_concepts
        self.emb = nn.Embedding(2 * n_concepts + 1, emb_dim, padding_idx=0)  # token 0 = padding
        self.rt_proj = nn.Linear(2, emb_dim) if use_rt else None  # [log-time z-score, missing flag]
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_concepts)

    def forward(self, tokens: torch.Tensor, rt: torch.Tensor | None = None) -> torch.Tensor:
        """tokens [B, T] (+ rt [B, T, 2]) -> logits [B, T, n_concepts] for the NEXT answer."""
        x = self.emb(tokens)
        if self.rt_proj is not None and rt is not None:
            x = x + self.rt_proj(rt)
        h, _ = self.lstm(x)
        return self.out(self.drop(h))


def rt_features(seconds, mean: float, std: float) -> np.ndarray:
    """[standardised log(1 + seconds), missing flag]; times are clipped to 0-600 s."""
    s = np.asarray(seconds, np.float64)
    missing = ~np.isfinite(s)
    z = (np.log1p(np.clip(np.where(missing, 0.0, s), 0, 600)) - mean) / std
    return np.column_stack([np.where(missing, 0.0, z), missing]).astype(np.float32)


def make_windows(events: pd.DataFrame, concept_index: dict[str, int], max_len: int = 200,
                 rt_stats: tuple[float, float] | None = None):
    """List of (concepts, answers, row_positions, response-time features) per window."""
    ev = events.reset_index(drop=True)
    order = np.lexsort((ev["timestamp"].to_numpy(), ev["user_id"].to_numpy()))
    q = ev["concept_id"].map(concept_index).to_numpy(np.int64)[order]
    a = ev["correct"].to_numpy(np.int64)[order]
    rt = None
    if rt_stats is not None:
        rt = rt_features(ev["response_time"].to_numpy(np.float64)[order], *rt_stats)
    users = ev["user_id"].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    ends = np.r_[starts[1:], len(users)]
    windows = []
    for s, e in zip(starts, ends, strict=True):
        for w in range(s, e - 1, max_len):
            stop = min(w + max_len + 1, e)
            windows.append((q[w:stop], a[w:stop], order[w:stop], None if rt is None else rt[w:stop]))
    return windows


class DKT:
    name = "DKT (LSTM)"

    def __init__(self, emb_dim: int = 64, hidden: int = 128, dropout: float = 0.2, max_len: int = 200,
                 batch_size: int = 64, lr: float = 1e-3, epochs: int = 40, patience: int = 5,
                 device: str | None = None, seed: int = 0, use_response_time: bool = False):
        self.emb_dim, self.hidden, self.dropout, self.max_len = emb_dim, hidden, dropout, max_len
        self.batch_size, self.lr, self.epochs, self.patience, self.seed = batch_size, lr, epochs, patience, seed
        self.use_response_time = use_response_time
        self.rt_stats_: tuple[float, float] | None = None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _windows(self, events: pd.DataFrame):
        return make_windows(events, self.concept_index_, self.max_len, self.rt_stats_)

    def _tensors(self, windows):
        n = self.net_.n_concepts
        T = max(len(w[0]) for w in windows) - 1
        tok = np.zeros((len(windows), T), np.int64)
        tq = np.zeros((len(windows), T), np.int64)
        ta = np.zeros((len(windows), T), np.float32)
        mask = np.zeros((len(windows), T), bool)
        rt = np.zeros((len(windows), T, 2), np.float32) if self.rt_stats_ is not None else None
        for i, (q, a, _, r) in enumerate(windows):
            L = len(q) - 1
            tok[i, :L] = 1 + q[:-1] + n * a[:-1]
            tq[i, :L], ta[i, :L], mask[i, :L] = q[1:], a[1:], True
            if rt is not None:
                rt[i, :L] = r[:-1]  # times of the answers the model has already seen
        to = lambda x: None if x is None else torch.from_numpy(x).to(self.device)  # noqa: E731
        return to(tok), to(tq), to(ta), to(mask), to(rt)

    def _batch_logits(self, tok, tq, rt=None):
        return self.net_(tok, rt).gather(2, tq.unsqueeze(-1)).squeeze(-1)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, concepts: list[str], verbose: bool = True) -> DKT:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.concept_index_ = {c: i for i, c in enumerate(sorted(concepts))}
        if self.use_response_time:
            logs = np.log1p(np.clip(train["response_time"].dropna().to_numpy(np.float64), 0, 600))
            self.rt_stats_ = (float(logs.mean()), float(logs.std() + 1e-6))
        self.net_ = DKTNet(len(self.concept_index_), self.emb_dim, self.hidden, self.dropout,
                           use_rt=self.use_response_time).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        wins = self._windows(train)
        best_auc, best_state, bad, self.history_ = -1.0, None, 0, []
        for epoch in range(self.epochs):
            self.net_.train()
            perm = rng.permutation(len(wins))
            total = 0.0
            for i in range(0, len(wins), self.batch_size):
                tok, tq, ta, mask, rt = self._tensors([wins[j] for j in perm[i:i + self.batch_size]])
                loss = loss_fn(self._batch_logits(tok, tq, rt)[mask], ta[mask])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(tq)
            p, m = self.predict(val)
            auc = roc_auc_score(val["correct"].to_numpy()[m], p[m])
            self.history_.append({"epoch": epoch + 1, "train_loss": total / len(wins), "val_auc": auc})
            if verbose:
                print(f"  epoch {epoch + 1:2d}  train BCE {total / len(wins):.4f}  val AUC {auc:.4f}", flush=True)
            if auc > best_auc + 1e-4:
                best_auc, best_state, bad = auc, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_val_auc_ = best_auc
        return self

    @torch.no_grad()
    def predict(self, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """P(correct) per row of `events`, plus a mask of rows that got a prediction
        (all except each student's first answer)."""
        self.net_.eval()
        out = np.full(len(events), np.nan)
        wins = self._windows(events)
        for i in range(0, len(wins), 256):
            chunk = wins[i:i + 256]
            tok, tq, _, _mask, rt = self._tensors(chunk)
            prob = torch.sigmoid(self._batch_logits(tok, tq, rt)).cpu().numpy()
            for j, (_, _, rows, _) in enumerate(chunk):
                out[rows[1:]] = prob[j, :len(rows) - 1]
        return out, ~np.isnan(out)

    @torch.no_grad()
    def mastery_vector(self, history: pd.DataFrame) -> pd.Series:
        """P(next answer right) for EVERY concept after reading one student's history."""
        self.net_.eval()
        h = history.sort_values("timestamp")
        q = h["concept_id"].map(self.concept_index_).to_numpy(np.int64)
        tok = torch.from_numpy(1 + q + self.net_.n_concepts * h["correct"].to_numpy(np.int64))
        rt = None
        if self.rt_stats_ is not None:
            rt = torch.from_numpy(rt_features(h["response_time"].to_numpy(np.float64), *self.rt_stats_))
            rt = rt[None].to(self.device)
        prob = torch.sigmoid(self.net_(tok[None].to(self.device), rt)[0, -1]).cpu().numpy()
        return pd.Series(prob, index=sorted(self.concept_index_, key=self.concept_index_.get))

    def save(self, path: Path) -> None:
        torch.save({"state_dict": self.net_.state_dict(), "concept_index": self.concept_index_,
                    "rt_stats": self.rt_stats_,
                    "config": {"emb_dim": self.emb_dim, "hidden": self.hidden, "dropout": self.dropout,
                               "max_len": self.max_len, "use_response_time": self.use_response_time}}, path)
        Path(path).with_suffix(".json").write_text(json.dumps(
            {"concepts": len(self.concept_index_), "best_val_auc": self.best_val_auc_,
             "use_response_time": self.use_response_time, "history": self.history_}, indent=1))

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> DKT:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**ckpt["config"], device=device)
        m.concept_index_ = ckpt["concept_index"]
        m.rt_stats_ = ckpt.get("rt_stats")
        m.net_ = DKTNet(len(m.concept_index_), m.emb_dim, m.hidden, m.dropout,
                        use_rt=m.use_response_time).to(m.device)
        m.net_.load_state_dict(ckpt["state_dict"])
        return m
