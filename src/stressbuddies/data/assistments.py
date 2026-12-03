"""ASSISTments 2009-2010 skill-builder (corrected) -> Stress Buddies event log + user split.

The output uses the same columns as the API's answer_events table:

    user_id, concept_id, timestamp, correct, response_time

ASSISTments 2009 has no wall-clock time, so `timestamp` is the order_id (it grows with time) and is
only used for ordering. response_time = ms_first_response / 1000 (seconds).

Cleaning, "strict" mode (default):
  * drop rows without a skill tag
  * one row per answer (order_id). A problem tagged with several skills appears several times in
    the raw file with the SAME answer. Keeping the copies lets a model "predict" the second copy from
    the first - one reason early DKT results were too optimistic. We merge the skills into one
    combined concept, e.g. "10_24".
"expanded" mode keeps one row per (answer, skill) like many papers did - only for comparison.

Split: by student (70% train / 10% val / 20% test). Within a student, answers stay in time order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stressbuddies.paths import PROCESSED, RAW

RAW_FILE = RAW / "assistments" / "skill_builder_data_corrected.csv"
OUT_DIR = PROCESSED / "assistments"

_USECOLS = [
    "order_id", "user_id", "problem_id", "original", "correct", "attempt_count",
    "ms_first_response", "skill_id", "skill_name", "answer_type", "opportunity",
]


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    return pd.read_csv(path, usecols=_USECOLS, encoding="latin-1", low_memory=False,
                       dtype={"skill_id": "string", "skill_name": "string"})


def _clean_skill(s: pd.Series) -> pd.Series:
    return s.str.strip().str.replace(r"\.0$", "", regex=True)


def to_events(raw: pd.DataFrame, mode: str = "strict") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, concepts). events is sorted by (user_id, timestamp)."""
    if mode not in {"strict", "expanded"}:
        raise ValueError("mode must be 'strict' or 'expanded'")
    df = raw.dropna(subset=["skill_id"]).copy()
    df["skill_id"] = _clean_skill(df["skill_id"])
    df["skill_name"] = df["skill_name"].fillna("unknown")
    df = df.drop_duplicates(["order_id", "skill_id"])  # exact (answer, skill) repeats
    df["correct"] = (df["correct"] >= 1).astype(np.int8)

    if mode == "strict":
        df = df.sort_values(["order_id", "skill_id"], kind="stable")
        g = df.groupby("order_id", sort=False)
        combined = g["skill_id"].agg("_".join)
        names = g["skill_name"].agg(" + ".join)
        df = g.first()
        df["skill_id"] = combined
        df["skill_name"] = names
        df = df.reset_index()

    events = pd.DataFrame(
        {
            "user_id": df["user_id"].astype(np.int64),
            "concept_id": df["skill_id"].astype(str),
            "timestamp": df["order_id"].astype(np.int64),
            "correct": df["correct"].astype(np.int8),
            "response_time": (df["ms_first_response"].clip(lower=0) / 1000.0).astype(np.float32),
            "problem_id": df["problem_id"].astype(np.int64),
            "original": df["original"].astype(np.int8),
        }
    ).sort_values(["user_id", "timestamp"], kind="stable", ignore_index=True)

    concepts = (
        pd.DataFrame({"concept_id": df["skill_id"].astype(str), "name": df["skill_name"].astype(str)})
        .groupby("concept_id")
        .agg(name=("name", "first"), n_events=("name", "size"))
        .reset_index()
        .sort_values("n_events", ascending=False, ignore_index=True)
    )
    return events, concepts


def user_split(events: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.2,
               seed: int = 42) -> pd.Series:
    """Assign every student to exactly one of train / val / test."""
    users = np.sort(events["user_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n_test = round(len(users) * test_frac)
    n_val = round(len(users) * val_frac)
    label = {u: "test" for u in users[:n_test]}
    label.update({u: "val" for u in users[n_test:n_test + n_val]})
    label.update({u: "train" for u in users[n_test + n_val:]})
    return events["user_id"].map(label)


def build(mode: str = "strict", raw_path: Path = RAW_FILE, out_dir: Path = OUT_DIR) -> dict:
    out = out_dir / mode
    out.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_path)
    events, concepts = to_events(raw, mode=mode)
    events["split"] = user_split(events)
    events.to_parquet(out / "events.parquet", index=False)
    concepts.to_parquet(out / "concepts.parquet", index=False)
    meta = {
        "mode": mode,
        "raw_rows": len(raw),
        "raw_rows_without_skill": int(raw["skill_id"].isna().sum()),
        "events": len(events),
        "users": int(events["user_id"].nunique()),
        "concepts": int(events["concept_id"].nunique()),
        "multi_skill_concepts": int(concepts["concept_id"].str.contains("_").sum()),
        "share_correct": float(events["correct"].mean()),
        "events_per_split": events["split"].value_counts().to_dict(),
        "users_per_split": events.groupby("split")["user_id"].nunique().to_dict(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_events(mode: str = "strict", out_dir: Path = OUT_DIR) -> pd.DataFrame:
    return pd.read_parquet(out_dir / mode / "events.parquet")
