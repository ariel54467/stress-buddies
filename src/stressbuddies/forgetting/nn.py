"""M3: a small neural net for P(still remember). Runs on the GPU when there is one.

Numeric inputs are log-transformed and standardised; categorical inputs (language pair, part of
speech) get small learned embeddings. Trained with binary cross-entropy on soft labels.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

LOG_COLUMNS = {"delta_days", "history_seen", "history_correct", "history_wrong",
               "user_prior_n", "item_prior_n"}


class RecallMLP(nn.Module):
    def __init__(self, n_numeric: int, cat_sizes: list[int], emb_dim: int = 8,
                 hidden: tuple[int, ...] = (128, 64), dropout: float = 0.1):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(n + 1, emb_dim) for n in cat_sizes)  # +1 = unknown
        layers: list[nn.Module] = []
        d = n_numeric + emb_dim * len(cat_sizes)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat(parts, dim=1)).squeeze(1)


class NeuralRecallModel:
    name = "Small neural net (MLP)"

    def __init__(self, hidden=(128, 64), epochs: int = 6, batch_size: int = 8192, lr: float = 2e-3,
                 weight_decay: float = 1e-5, device: str | None = None, seed: int = 0):
        self.hidden, self.epochs, self.batch_size = hidden, epochs, batch_size
        self.lr, self.weight_decay, self.seed = lr, weight_decay, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ----- preprocessing --------------------------------------------------------------------
    def _split(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        num = []
        for c in self.num_cols_:
            v = X[c].to_numpy(np.float32)
            num.append(np.log1p(np.maximum(v, 0)) if c in LOG_COLUMNS else v)
        num = (np.column_stack(num) - self.mean_) / self.std_
        cats = [np.where(X[c].cat.codes.to_numpy() < 0, n, X[c].cat.codes.to_numpy())
                for c, n in zip(self.cat_cols_, self.cat_sizes_, strict=True)]
        cat = np.column_stack(cats).astype(np.int64) if cats else np.zeros((len(X), 0), np.int64)
        return num.astype(np.float32), cat

    def _tensors(self, X: pd.DataFrame):
        num, cat = self._split(X)
        return torch.from_numpy(num).to(self.device), torch.from_numpy(cat).to(self.device)

    # ----- training -------------------------------------------------------------------------
    def fit(self, X_tr: pd.DataFrame, y_tr, X_va: pd.DataFrame, y_va, verbose: bool = True,
            w_tr=None, w_va=None):
        """w_tr / w_va: optional row weights (answers per row), so the loss is per answer."""
        torch.manual_seed(self.seed)
        self.cat_cols_ = [c for c in X_tr.columns if isinstance(X_tr[c].dtype, pd.CategoricalDtype)]
        self.num_cols_ = [c for c in X_tr.columns if c not in self.cat_cols_]
        self.cat_sizes_ = [len(X_tr[c].cat.categories) for c in self.cat_cols_]
        raw = np.column_stack([
            np.log1p(np.maximum(X_tr[c].to_numpy(np.float32), 0)) if c in LOG_COLUMNS
            else X_tr[c].to_numpy(np.float32) for c in self.num_cols_])
        self.mean_, self.std_ = raw.mean(0), raw.std(0) + 1e-6
        del raw

        xn, xc = self._tensors(X_tr)
        y = torch.tensor(np.array(y_tr, dtype=np.float32), device=self.device)
        vn, vc = self._tensors(X_va)
        vy = torch.tensor(np.array(y_va, dtype=np.float32), device=self.device)
        ones = lambda m: np.ones(m, np.float32)  # noqa: E731
        w = torch.tensor(np.array(ones(len(y)) if w_tr is None else w_tr, dtype=np.float32), device=self.device)
        vw = torch.tensor(np.array(ones(len(vy)) if w_va is None else w_va, dtype=np.float32), device=self.device)

        self.model_ = RecallMLP(len(self.num_cols_), self.cat_sizes_, hidden=self.hidden).to(self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * ((len(y) + self.batch_size - 1) // self.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        best, best_state, self.history_ = np.inf, None, []
        for epoch in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(y), device=self.device)
            for i in range(0, len(y), self.batch_size):
                idx = perm[i:i + self.batch_size]
                per_row = loss_fn(self.model_(xn[idx], xc[idx]), y[idx])
                loss = (per_row * w[idx]).sum() / w[idx].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            val_loss = self._loss(vn, vc, vy, vw)
            self.history_.append(val_loss)
            if verbose:
                print(f"  epoch {epoch + 1}/{self.epochs}  val BCE {val_loss:.5f}")
            if val_loss < best:
                best, best_state = val_loss, copy.deepcopy(self.model_.state_dict())
        self.model_.load_state_dict(best_state)
        del xn, xc, y, w, vn, vc, vy, vw
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def _logits(self, xn, xc) -> torch.Tensor:
        self.model_.eval()
        return torch.cat([self.model_(xn[i:i + 65536], xc[i:i + 65536]) for i in range(0, len(xn), 65536)])

    def _loss(self, xn, xc, y, w) -> float:
        per_row = nn.functional.binary_cross_entropy_with_logits(self._logits(xn, xc), y, reduction="none")
        return float((per_row * w).sum() / w.sum())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        xn, xc = self._tensors(X)
        return torch.sigmoid(self._logits(xn, xc)).double().cpu().numpy()
