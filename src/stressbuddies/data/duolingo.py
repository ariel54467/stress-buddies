"""Duolingo half-life regression (HLR) data -> clean, time-split parquet files.

One raw row = one word practised by one user in one session:

    p_recall         share of correct answers for the word in this session   <- the label
    timestamp        unix time of the session
    delta            seconds since the user last saw this word               <- "time since last review"
    history_seen     times the user saw the word before this session
    history_correct  times the user got it right before this session
    session_seen     attempts in THIS session  (outcome -> never used as a feature)
    session_correct  correct answers in THIS session (outcome -> never used as a feature)
    user_id, learning_language, ui_language, lexeme_id, lexeme_string

Extra features we add, all computed ONLY from earlier sessions (no peeking at the future):

    user_prior_n / user_prior_c   attempts / correct answers of this user in earlier sessions
    item_prior_n / item_prior_c   attempts / correct answers on this word by ALL users earlier
    user_n_last20 / _c_last20     the user's last 20 (and 100) attempts / correct ones ("recent form")

The split is by time: train = first 80% of rows, val = next 10%, test = last 10%.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from stressbuddies.events import RECENT_ANSWERS, last_k_counts, prior_counts  # same logic as the API
from stressbuddies.paths import PROCESSED, RAW

RAW_FILE = RAW / "duolingo" / "settles.acl16.learning_traces.13m.csv.gz"
OUT_DIR = PROCESSED / "duolingo"
SECONDS_PER_DAY = 86_400.0

_DICT = pa.dictionary(pa.int32(), pa.string())
_COLUMN_TYPES = {
    "p_recall": pa.float32(),
    "timestamp": pa.int64(),
    "delta": pa.int64(),
    "user_id": _DICT,
    "learning_language": _DICT,
    "ui_language": _DICT,
    "lexeme_id": _DICT,
    "lexeme_string": _DICT,
    "history_seen": pa.int32(),
    "history_correct": pa.int32(),
    "session_seen": pa.int32(),
    "session_correct": pa.int32(),
}


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the gzipped CSV (~1.3 GB uncompressed) with pyarrow; strings become categoricals."""
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(column_types=_COLUMN_TYPES))
    return table.to_pandas()


_TAG = re.compile(r"<([^>]+)>")


def part_of_speech(lexeme_string: str) -> str:
    """'lernt/lernen<vblex><pri><p3><sg>' -> 'vblex'.  Wildcard tags like <*sf> are skipped."""
    lemma_part = lexeme_string.split("/", 1)[-1]
    for tag in _TAG.findall(lemma_part):
        if not tag.startswith("*"):
            return tag
    return "unk"


def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rows, lexeme_vocab). Rows are sorted by time."""
    raw = raw.sort_values("timestamp", kind="stable", ignore_index=True)

    # language pair as one small categorical, e.g. "de<-en" = German learned by English speakers
    learn, ui = raw["learning_language"], raw["ui_language"]
    n_ui = len(ui.cat.categories)
    pair = learn.cat.codes.to_numpy(np.int32) * n_ui + ui.cat.codes.to_numpy(np.int32)
    uniq_pair, pair_code = np.unique(pair, return_inverse=True)
    pair_names = [f"{learn.cat.categories[p // n_ui]}<-{ui.cat.categories[p % n_ui]}" for p in uniq_pair]
    lang = pd.Categorical.from_codes(pair_code.astype(np.int32), categories=pair_names)

    # one vocab row per word; part-of-speech tag computed on ~20k unique words, then mapped back
    lex = raw["lexeme_id"].cat.codes.to_numpy(np.int32)
    uniq_lex, first_idx = np.unique(lex, return_index=True)
    vocab = pd.DataFrame(
        {
            "lexeme": uniq_lex,
            "lexeme_id": raw["lexeme_id"].iloc[first_idx].astype(str).to_numpy(),
            "lexeme_string": raw["lexeme_string"].iloc[first_idx].astype(str).to_numpy(),
            "lang": pd.Categorical.from_codes(pair_code[first_idx].astype(np.int32), categories=pair_names),
        }
    )
    vocab["pos"] = vocab["lexeme_string"].map(part_of_speech)
    pos_names = sorted(vocab["pos"].unique())
    pos_code_of_lexeme = np.zeros(lex.max() + 1, dtype=np.int32)
    pos_code_of_lexeme[uniq_lex] = pd.Categorical(vocab["pos"], categories=pos_names).codes
    pos = pd.Categorical.from_codes(pos_code_of_lexeme[lex], categories=pos_names)

    user = raw["user_id"].cat.codes.to_numpy(np.int32)
    ts = raw["timestamp"].to_numpy(np.int64)
    s_seen = raw["session_seen"].to_numpy(np.int32)
    s_corr = raw["session_correct"].to_numpy(np.int32)
    user_n, user_c = prior_counts(user, ts, s_seen, s_corr)
    item_n, item_c = prior_counts(lex, ts, s_seen, s_corr)
    recent = {}  # the user's last 20 / 100 answers ("recent form"), same code as the API
    for k in RECENT_ANSWERS:
        rn, rc = last_k_counts(user, ts, s_seen, s_corr, k)
        recent[f"user_n_last{k}"], recent[f"user_c_last{k}"] = rn.astype(np.int32), rc.astype(np.int32)

    rows = pd.DataFrame(
        {
            "timestamp": ts,
            "user": user,
            "lexeme": lex,
            "lang": lang,
            "pos": pos,
            "p_recall": raw["p_recall"].to_numpy(np.float32),
            "delta_days": (raw["delta"].to_numpy(np.float64) / SECONDS_PER_DAY).astype(np.float32),
            "history_seen": raw["history_seen"].to_numpy(np.int32),
            "history_correct": raw["history_correct"].to_numpy(np.int32),
            "session_seen": s_seen,
            "session_correct": s_corr,
            "user_prior_n": user_n.astype(np.int32),
            "user_prior_c": user_c.astype(np.int32),
            "item_prior_n": item_n.astype(np.int32),
            "item_prior_c": item_c.astype(np.int32),
            **recent,
        }
    )
    rows["history_wrong"] = (rows["history_seen"] - rows["history_correct"]).astype(np.int32)
    return rows, vocab


def time_split(rows: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1):
    """Split by time: everything in val/test happens after everything in train."""
    ts = rows["timestamp"].to_numpy()
    t_val = int(np.quantile(ts, 1.0 - val_frac - test_frac))
    t_test = int(np.quantile(ts, 1.0 - test_frac))
    train = rows[ts < t_val].reset_index(drop=True)
    val = rows[(ts >= t_val) & (ts < t_test)].reset_index(drop=True)
    test = rows[ts >= t_test].reset_index(drop=True)
    train_users = np.unique(train["user"].to_numpy())
    for part in (val, test):
        part["user_in_train"] = np.isin(part["user"].to_numpy(), train_users)
    train["user_in_train"] = True
    return train, val, test, {"t_val": t_val, "t_test": t_test}


def build(raw_path: Path = RAW_FILE, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, vocab = preprocess(load_raw(raw_path))
    train, val, test, cut = time_split(rows)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
    vocab.to_parquet(out_dir / "lexeme_vocab.parquet", index=False)
    meta = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "users": int(rows["user"].nunique()),
        "lexemes": int(rows["lexeme"].nunique()),
        "time_range_utc": [
            str(pd.to_datetime(rows["timestamp"].min(), unit="s")),
            str(pd.to_datetime(rows["timestamp"].max(), unit="s")),
        ],
        "cutoffs_utc": {k: str(pd.to_datetime(v, unit="s")) for k, v in cut.items()},
        "test_rows_from_users_unseen_in_train": float((~test["user_in_train"]).mean()),
        "train_mean_p_recall": float(train["p_recall"].mean()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_split(name: str, columns: list[str] | None = None, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    return pd.read_parquet(out_dir / f"{name}.parquet", columns=columns)
