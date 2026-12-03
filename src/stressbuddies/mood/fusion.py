"""Combine the three mood inputs into ONE reading the coach can use.

Trust order (the user's own words beat our guesses):
    1. a check-in from the last 12 hours      ("energy 2, stress 4")
    2. a chat message from the last 6 hours   (text model; fatigue words; never stored as text)
    3. behaviour rules from the answer log    (late nights, slower answers, falling accuracy ...)
    4. nothing notable -> "okay"
Lower-trust signals that disagree are still listed in `reasons`, so the buddy can explain itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from stressbuddies.mood.behaviour import BehaviourReading
from stressbuddies.mood.states import checkin_state

CHECKIN_FRESH_HOURS = 12
TEXT_FRESH_HOURS = 6
MIN_TEXT_CONFIDENCE = 0.5


@dataclass
class MoodReading:
    state: str
    confidence: float
    source: str  # checkin | text | behaviour | none
    reasons: list[str] = field(default_factory=list)
    energy: int | None = None  # 1-5, from the latest check-in
    stress: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _age_hours(when, now) -> float:
    return (pd.Timestamp(now) - pd.Timestamp(when)).total_seconds() / 3600.0


def fuse(now, checkin: dict | None = None, text: dict | None = None,
         behaviour: BehaviourReading | None = None) -> MoodReading:
    """checkin: {timestamp, energy, stress}; text: {timestamp, state, confidence}; times tz-aware."""
    notes = []
    energy = stress = None
    if checkin is not None:
        energy, stress = int(checkin["energy"]), int(checkin["stress"])
        if _age_hours(checkin["timestamp"], now) <= CHECKIN_FRESH_HOURS:
            state = checkin_state(energy, stress)
            reading = MoodReading(state, 0.9, "checkin", [f"check-in: energy {energy}/5, stress {stress}/5"],
                                  energy, stress)
            if behaviour is not None and behaviour.state and behaviour.state != state:
                reading.reasons.append(f"(study habits suggest {behaviour.state}: {', '.join(behaviour.reasons)})")
            return reading
        notes.append("last check-in is older than 12 h")
    if (text is not None and _age_hours(text["timestamp"], now) <= TEXT_FRESH_HOURS
            and text["confidence"] >= MIN_TEXT_CONFIDENCE):
        reading = MoodReading(text["state"], round(0.7 * text["confidence"], 3), "text",
                              [f"recent chat sounds {text['state']}"], energy, stress)
        if behaviour is not None and behaviour.state and behaviour.state != text["state"]:
            reading.reasons.append(f"(study habits suggest {behaviour.state}: {', '.join(behaviour.reasons)})")
        return reading
    if behaviour is not None and behaviour.state:
        return MoodReading(behaviour.state, behaviour.confidence, "behaviour", list(behaviour.reasons),
                           energy, stress)
    extra = list(behaviour.reasons) if behaviour is not None else []
    return MoodReading("okay", 0.3, "none", notes + extra or ["no mood signals"], energy, stress)
