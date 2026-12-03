"""Weak-spot detection: concepts with LOW mastery and HIGH exam weight come first.

    knowledge_now = mastery x P(still remember)     (recall defaults to 1 if unknown)
    score         = exam_weight x (1 - knowledge_now)

Mastery comes from knowledge tracing (BKT), recall from the forgetting model, exam weights from the
student or the syllabus (default 1.0). Example: "Op-amps: 40% of the midterm, mastery 0.55" beats
"Units: 5% of the midterm, mastery 0.30".
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


def weak_spots(mastery: Mapping[str, float], exam_weight: Mapping[str, float] | None = None,
               recall: Mapping[str, float] | None = None, top_k: int | None = 5,
               default_weight: float = 1.0) -> pd.DataFrame:
    exam_weight = exam_weight or {}
    recall = recall or {}
    concepts = sorted(set(mastery) | set(exam_weight))
    df = pd.DataFrame({
        "concept_id": concepts,
        "mastery": [float(mastery.get(c, 0.0)) for c in concepts],  # never practised -> 0
        "p_recall": [float(recall.get(c, 1.0)) for c in concepts],
        "exam_weight": [float(exam_weight.get(c, default_weight)) for c in concepts],
    })
    df["knowledge_now"] = df["mastery"] * df["p_recall"]
    df["score"] = df["exam_weight"] * (1.0 - df["knowledge_now"])
    df = df.sort_values(["score", "exam_weight"], ascending=False, ignore_index=True)
    return df.head(top_k) if top_k else df
