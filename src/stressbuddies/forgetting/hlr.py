"""Half-life regression (Settles & Meeder, ACL 2016), written from scratch with NumPy.

    p_hat = 2^(-delta / h_hat)      predicted recall after `delta` days
    h_hat = 2^(theta . x)           predicted half-life in days

x = [1, sqrt(1 + times right), sqrt(1 + times wrong), one-hot(word)]

Loss for one row (paper, eq. 6):

    (p_hat - p)^2  +  alpha * (h_hat - h)^2  +  l2 * sum of theta_k^2 over the row's active features

where h = -delta / log2(p) is the half-life "observed" in the data. Instead of the paper's one-pass
SGD we minimise the mean loss with full-batch L-BFGS using exact gradients. use_lexemes=False gives
the "HLR -lex" variant whose 3 weights work for any concept, including EECS concepts the model has
never seen.

Speed: one loss + gradient pass over 10M rows takes ~1 s in NumPy (single-threaded), so a 300-step
fit took ~5 min. backend="auto" runs the same formulas in PyTorch (float64) on the GPU if there is
one (~50x faster), else on all CPU cores. backend="numpy" keeps the plain reference code; a unit
test checks both give the same loss and gradient.

objective="logloss" swaps the paper's squared errors for cross-entropy on p. Why: ~84% of rows are
perfect recall, so their observed half-life sits at the 274-day cap, and the paper's loss is happy to
push most predictions onto that cap (where it is flat). That reproduces the paper's MAE but gives
over-confident probabilities. Cross-entropy punishes "99% sure" on a forgotten word, so the weights
come out sensible (more wrong answers -> shorter half-life).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from stressbuddies.forgetting.baselines import MAX_HALF_LIFE, MIN_HALF_LIFE
from stressbuddies.metrics import clip_prob

LN2 = np.log(2.0)
P_MIN, P_MAX = 1e-4, 1.0 - 1e-4
Z_MIN, Z_MAX = np.log2(MIN_HALF_LIFE), np.log2(MAX_HALF_LIFE)
DENSE_NAMES = ["bias", "sqrt_right", "sqrt_wrong"]
BACKENDS = {"auto", "numpy", "cpu", "cuda"}


def resolve_backend(backend: str) -> str:
    """'auto' -> 'cuda' if PyTorch sees a GPU, else 'cpu' (PyTorch on all cores)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {sorted(BACKENDS)}")
    if backend != "auto":
        return backend
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a project dependency
        return "numpy"
    return "cuda" if torch.cuda.is_available() else "cpu"


def numpy_objective(X, t, p, h, lex, n_lex, reg_w, alpha, l2, logloss):
    """Mean loss and its exact gradient w.r.t. theta (reference implementation)."""
    n = len(t)

    def loss_and_grad(theta):
        z_raw = X @ theta[:3]
        if lex is not None:
            z_raw = z_raw + theta[3:][lex]
        inside = (z_raw > Z_MIN) & (z_raw < Z_MAX)
        hh = 2.0 ** np.clip(z_raw, Z_MIN, Z_MAX)
        pp = 2.0 ** (-t / hh)
        if logloss:  # cross-entropy; d/dz = (p_hat - p) / (1 - p_hat) * ln2^2 * t / h
            pc = np.clip(pp, P_MIN, P_MAX)
            loss = -np.mean(p * np.log(pc) + (1.0 - p) * np.log(1.0 - pc))
            g_z = (pc - p) / (1.0 - pc) * LN2 * LN2 * t / hh * inside
        else:  # paper: squared error on p and on the half-life
            dp, dh = pp - p, hh - h
            loss = np.mean(dp * dp + alpha * dh * dh)
            g_z = (2.0 * dp * pp * LN2 * LN2 * t / hh + 2.0 * alpha * dh * hh * LN2) * inside
        loss += l2 * np.sum(reg_w * theta * theta)
        grad = np.empty_like(theta)
        grad[:3] = X.T @ g_z / n
        if lex is not None:
            grad[3:] = np.bincount(lex, weights=g_z, minlength=n_lex) / n
        grad += 2.0 * l2 * reg_w * theta
        return loss, grad

    return loss_and_grad


def torch_objective(X, t, p, h, lex, n_lex, reg_w, alpha, l2, logloss, device):
    """Same maths as numpy_objective, in float64 PyTorch on `device`.

    The per-word gradient is a segment sum over rows sorted by word (cumulative sum, then the
    difference at each word's last row) instead of scatter-add, so results are deterministic.
    Every word index occurs at least once in the training rows, so no segment is empty.
    """
    import torch

    f64 = torch.float64
    dev = torch.device(device)
    def as_t(a, dtype=np.float64):  # copy: never share (possibly read-only) NumPy memory
        return torch.from_numpy(np.array(a, dtype=dtype)).to(dev)

    Xd, td, pd_, hd, reg = as_t(X), as_t(t), as_t(p), as_t(h), as_t(reg_w)
    n = len(t)
    if lex is not None:
        lex_d = as_t(lex, np.int64)
        order_d = as_t(np.argsort(lex, kind="stable"), np.int64)
        seg_end = as_t(np.cumsum(np.bincount(lex, minlength=n_lex)) - 1, np.int64)

    def loss_and_grad(theta):
        th = as_t(theta)
        z_raw = Xd @ th[:3]
        if lex is not None:
            z_raw = z_raw + th[3:][lex_d]
        inside = ((z_raw > Z_MIN) & (z_raw < Z_MAX)).to(f64)
        hh = torch.exp2(z_raw.clamp(Z_MIN, Z_MAX))
        pp = torch.exp2(-td / hh)
        if logloss:
            pc = pp.clamp(P_MIN, P_MAX)
            loss = -torch.mean(pd_ * torch.log(pc) + (1.0 - pd_) * torch.log(1.0 - pc))
            g_z = (pc - pd_) / (1.0 - pc) * (LN2 * LN2) * td / hh * inside
        else:
            dp, dh = pp - pd_, hh - hd
            loss = torch.mean(dp * dp + alpha * dh * dh)
            g_z = (2.0 * dp * pp * (LN2 * LN2) * td / hh + 2.0 * alpha * dh * hh * LN2) * inside
        loss = loss + l2 * torch.sum(reg * th * th)
        grad = torch.empty_like(th)
        grad[:3] = Xd.T @ g_z / n
        if lex is not None:
            csum = torch.cumsum(g_z[order_d], 0)[seg_end]
            grad[3:] = torch.diff(csum, prepend=csum.new_zeros(1)) / n
        grad = grad + 2.0 * l2 * reg * th
        return float(loss), grad.cpu().numpy()

    return loss_and_grad


class HalfLifeRegression:
    def __init__(self, alpha: float = 0.01, l2: float = 0.1, use_lexemes: bool = True,
                 max_iter: int = 300, objective: str = "paper", backend: str = "auto"):
        if objective not in {"paper", "logloss"}:
            raise ValueError("objective must be 'paper' or 'logloss'")
        self.alpha = alpha
        self.l2 = l2
        self.use_lexemes = use_lexemes
        self.max_iter = max_iter
        self.objective = objective
        self.backend = backend

    @property
    def name(self) -> str:
        return "HLR" if self.use_lexemes else "HLR -lex (portable)"

    # ----- features -------------------------------------------------------------------------
    @staticmethod
    def dense_features(df: pd.DataFrame) -> np.ndarray:
        right = np.sqrt(1.0 + df["history_correct"].to_numpy(np.float64))
        wrong = np.sqrt(1.0 + df["history_wrong"].to_numpy(np.float64))
        return np.column_stack([np.ones(len(df)), right, wrong])

    def _lex_index(self, df: pd.DataFrame) -> np.ndarray | None:
        if not self.use_lexemes:
            return None
        codes = df["lexeme"].to_numpy(np.int64)
        idx = np.full(len(codes), -1, np.int64)  # -1 = word never seen in training -> weight 0
        known = (codes >= 0) & (codes < len(self.lex_map_))
        idx[known] = self.lex_map_[codes[known]]
        return idx

    def _z(self, theta: np.ndarray, X: np.ndarray, lex: np.ndarray | None) -> np.ndarray:
        z = X @ theta[:3]
        if lex is not None:
            seen = lex >= 0
            z[seen] += theta[3:][lex[seen]]
        return z

    # ----- training -------------------------------------------------------------------------
    def objective_for(self, df: pd.DataFrame, backend: str | None = None):
        """(loss_and_grad, n_params) for `df`; also sets the word index used by predict()."""
        X = self.dense_features(df)
        t = df["delta_days"].to_numpy(np.float64)
        p = df["p_recall"].to_numpy(np.float64)
        h = np.clip(-t / np.log2(np.clip(p, P_MIN, P_MAX)), MIN_HALF_LIFE, MAX_HALF_LIFE)
        n = len(df)

        if self.use_lexemes:
            codes = df["lexeme"].to_numpy(np.int64)
            uniq = np.unique(codes)
            self.lex_map_ = np.full(codes.max() + 1, -1, np.int64)
            self.lex_map_[uniq] = np.arange(len(uniq))
            self.lex_codes_ = uniq
            lex = self.lex_map_[codes]
            n_lex = len(uniq)
            freq = np.bincount(lex, minlength=n_lex) / n
        else:
            lex, n_lex, freq = None, 0, np.zeros(0)
        # per-row L2 on the row's active features == frequency-weighted L2 on the word weights
        reg_w = np.r_[np.ones(3), freq]
        args = (X, t, p, h, lex, n_lex, reg_w, self.alpha, self.l2, self.objective == "logloss")
        backend = resolve_backend(backend or self.backend)
        if backend == "numpy":
            return numpy_objective(*args), 3 + n_lex
        return torch_objective(*args, device=backend), 3 + n_lex

    def fit(self, df: pd.DataFrame, verbose: bool = False) -> HalfLifeRegression:
        backend = resolve_backend(self.backend)
        loss_and_grad, n_params = self.objective_for(df, backend)
        res = minimize(loss_and_grad, np.zeros(n_params), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        del loss_and_grad  # frees the GPU copies of the data
        if backend == "cuda":
            import torch
            torch.cuda.empty_cache()
        self.theta_ = res.x
        self.fit_info_ = {"iterations": int(res.nit), "loss": float(res.fun), "converged": bool(res.success),
                          "backend": backend}
        return self

    # ----- prediction -----------------------------------------------------------------------
    def predict_half_life(self, df: pd.DataFrame) -> np.ndarray:
        z = self._z(self.theta_, self.dense_features(df), self._lex_index(df))
        return 2.0 ** np.clip(z, Z_MIN, Z_MAX)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        h = self.predict_half_life(df)
        return clip_prob(2.0 ** (-df["delta_days"].to_numpy(np.float64) / h))

    def dense_weights(self) -> dict[str, float]:
        return {k: float(v) for k, v in zip(DENSE_NAMES, self.theta_[:3], strict=True)}

    def word_weights(self) -> pd.Series:
        """Per-word weight (higher = remembered longer). Index = lexeme code."""
        if not self.use_lexemes:
            return pd.Series(dtype=float)
        return pd.Series(self.theta_[3:], index=self.lex_codes_)

    # ----- persistence ----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        if self.use_lexemes:
            np.savez_compressed(path.with_suffix(".npz"), theta=self.theta_, lex_codes=self.lex_codes_,
                                alpha=self.alpha, l2=self.l2)
        else:
            path.with_suffix(".json").write_text(json.dumps(
                {"model": "hlr_portable", "weights": self.dense_weights(), "objective": self.objective,
                 "alpha": self.alpha, "l2": self.l2,
                 "formula": "h = 2^(bias + w_right*sqrt(1+right) + w_wrong*sqrt(1+wrong)); p = 2^(-delta_days/h)"},
                indent=2))
