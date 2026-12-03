"""Project paths. Set STRESSBUDDIES_ROOT to point the code at another checkout."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("STRESSBUDDIES_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"
FIGURES = REPORTS / "figures"
