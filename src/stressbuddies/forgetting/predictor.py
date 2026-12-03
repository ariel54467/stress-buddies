"""Load the forgetting model that the API serves.

Preference order:
  0. models/forgetting_lgbm_own.txt (+ .json)       Phase 4: the same model retrained on Stress Buddies' own
                                                    answers, written by scripts/retrain_own_data.py --serve only
                                                    if it beat the public one (STRESSBUDDIES_FORGETTING=public
                                                    skips it)
  1. models/forgetting_lgbm_portable.txt (+ .json)  LightGBM on portable features (best portable model)
  2. models/hlr_portable.json                       3-weight half-life regression
  3. DEFAULT_HLR_WEIGHTS below                      so the API still works before any training

"Portable" = features that exist for any concept in any course (see forgetting/features.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from stressbuddies.forgetting.baselines import MAX_HALF_LIFE, MIN_HALF_LIFE
from stressbuddies.forgetting.features import make_features
from stressbuddies.metrics import clip_prob
from stressbuddies.paths import MODELS

LGBM_FILE = "forgetting_lgbm_portable.txt"
LGBM_META = "forgetting_lgbm_portable.json"
OWN_FILE, OWN_META = "forgetting_lgbm_own.txt", "forgetting_lgbm_own.json"  # Phase 4 (stressbuddies.retrain)
HLR_FILE = "hlr_portable.json"

# Fallback = "HLR -lex, log-loss objective" weights fitted on the Duolingo training split
# (scripts/train_forgetting.py, 1 Dec 2026). More wrong answers -> shorter half-life.
DEFAULT_HLR_WEIGHTS = {"bias": 6.648, "sqrt_right": 0.118, "sqrt_wrong": -0.837}


class LGBMRecallModel:
    kind = "lightgbm-portable"

    def __init__(self, booster: lgb.Booster, meta: dict):
        self.booster = booster
        self.meta = meta
        self.features: list[str] = meta["features"]
        self.prior_mean: float = meta["prior_mean"]

    @classmethod
    def load(cls, models_dir: Path, file: str = LGBM_FILE, meta_file: str = LGBM_META) -> LGBMRecallModel:
        meta = json.loads((models_dir / meta_file).read_text())
        model = cls(lgb.Booster(model_file=str(models_dir / file)), meta)
        if file == OWN_FILE:
            model.kind = "lightgbm-own-data"
        return model

    def predict(self, state: pd.DataFrame) -> np.ndarray:
        X = make_features(state, self.prior_mean, self.features)
        return clip_prob(self.booster.predict(X))


class HLRRecallModel:
    kind = "hlr-portable"

    def __init__(self, weights: dict[str, float], source: str = "default"):
        self.weights = weights
        self.source = source

    def half_life(self, state: pd.DataFrame) -> np.ndarray:
        w = self.weights
        z = (w["bias"] + w["sqrt_right"] * np.sqrt(1.0 + state["history_correct"].to_numpy(np.float64))
             + w["sqrt_wrong"] * np.sqrt(1.0 + state["history_wrong"].to_numpy(np.float64)))
        return np.clip(2.0 ** z, MIN_HALF_LIFE, MAX_HALF_LIFE)

    def predict(self, state: pd.DataFrame) -> np.ndarray:
        return clip_prob(2.0 ** (-state["delta_days"].to_numpy(np.float64) / self.half_life(state)))


def load_recall_model(models_dir: Path | str = MODELS):
    models_dir = Path(models_dir)
    if (os.environ.get("STRESSBUDDIES_FORGETTING", "auto") != "public" and (models_dir / OWN_FILE).exists()
            and (models_dir / OWN_META).exists() and json.loads((models_dir / OWN_META).read_text()).get("serve")):
        return LGBMRecallModel.load(models_dir, OWN_FILE, OWN_META)
    if (models_dir / LGBM_FILE).exists() and (models_dir / LGBM_META).exists():
        return LGBMRecallModel.load(models_dir)
    if (models_dir / HLR_FILE).exists():
        return HLRRecallModel(json.loads((models_dir / HLR_FILE).read_text())["weights"], source=HLR_FILE)
    return HLRRecallModel(DEFAULT_HLR_WEIGHTS, source="built-in default")
