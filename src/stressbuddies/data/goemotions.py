"""GoEmotions (Demszky et al., ACL 2020) -> the five study-buddy mood states.

58k English Reddit comments, each labelled with 1-3 of 27 emotions or "neutral"; official splits
train 43,410 / dev 5,426 / test 5,427. Every comment is collapsed to ONE state with
stressbuddies.mood.states.collapse (when emotions disagree: stressed > frustrated > tired > motivated > okay).

    uv run python scripts/download_data.py goemotions
    uv run python scripts/prepare_data.py goemotions   # -> data/processed/goemotions/{train,dev,test}.parquet
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from stressbuddies.mood.states import GOEMOTIONS, STATES, collapse
from stressbuddies.paths import PROCESSED, RAW

RAW_DIR = RAW / "goemotions"
OUT_DIR = PROCESSED / "goemotions"
SPLITS = ("train", "dev", "test")


def load_raw(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / f"{split}.tsv", sep="\t", header=None, names=["text", "labels", "id"],
                       quoting=csv.QUOTE_NONE, keep_default_na=False, dtype=str, encoding="utf-8")


def to_states(raw: pd.DataFrame) -> pd.DataFrame:
    ids = raw["labels"].str.split(",").map(lambda xs: [int(x) for x in xs])
    return pd.DataFrame({
        "id": raw["id"],
        "text": raw["text"],
        "emotions": ids.map(lambda xs: ",".join(GOEMOTIONS[i] for i in xs)),
        "state": ids.map(collapse),
    })


def build(raw_dir: Path = RAW_DIR, out_dir: Path = OUT_DIR) -> dict:
    names = (raw_dir / "emotions.txt").read_text(encoding="utf-8").split()
    if names != GOEMOTIONS:
        raise ValueError("emotions.txt order differs from stressbuddies.mood.states.GOEMOTIONS")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"rows": {}, "state_share": {}}
    for split in SPLITS:
        df = to_states(load_raw(split, raw_dir))
        df.to_parquet(out_dir / f"{split}.parquet", index=False)
        meta["rows"][split] = len(df)
        meta["state_share"][split] = df["state"].value_counts(normalize=True).reindex(STATES).round(4).to_dict()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_split(split: str, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    return pd.read_parquet(out_dir / f"{split}.parquet")
