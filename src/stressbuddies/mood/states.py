"""The five mood states and how every input maps onto them.

    motivated   positive and energised: ready for harder material
    okay        neutral: business as usual
    tired       low energy / low mood: short sessions, then rest
    stressed    anxious, under pressure: calm, exam-shaped practice
    frustrated  annoyed or stuck: change the approach (worked examples, a break)

GoEmotions (Demszky et al., ACL 2020) labels Reddit comments with 27 emotions + neutral. We collapse
them into the five states. GoEmotions has NO fatigue label, so "tired" is learned from the
low-energy negative emotions (sadness, grief, remorse, disappointment) and topped up with a small
fatigue word list (FATIGUE_WORDS, e.g. "exhausted", "好累"). The words "sad" or "depressed" never
reach the user: states only steer study suggestions (no diagnoses - see the guardrails).
"""

from __future__ import annotations

import re

STATES = ["motivated", "okay", "tired", "stressed", "frustrated"]

# GoEmotions label order (google-research/goemotions/data/emotions.txt)
GOEMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
]

EMOTION_TO_STATE = {
    # positive, energised
    "admiration": "motivated", "amusement": "motivated", "desire": "motivated",
    "excitement": "motivated", "gratitude": "motivated", "joy": "motivated", "love": "motivated",
    "optimism": "motivated", "pride": "motivated",
    # calm / neutral. Curiosity sits here (the GoEmotions authors group it as "ambiguous", not
    # positive): study chat is full of questions, and "can you explain KCL again?" is not a mood.
    "approval": "okay", "caring": "okay", "curiosity": "okay", "neutral": "okay", "realization": "okay",
    "relief": "okay", "surprise": "okay",
    # low-energy negative ("sadness" family in Ekman's grouping, minus embarrassment)
    "disappointment": "tired", "grief": "tired", "remorse": "tired", "sadness": "tired",
    # anxious
    "embarrassment": "stressed", "fear": "stressed", "nervousness": "stressed",
    # irritated or stuck
    "anger": "frustrated", "annoyance": "frustrated", "confusion": "frustrated", "disapproval": "frustrated",
    "disgust": "frustrated",
}
# When one comment has emotions from several states, keep the one the buddy most needs to notice.
PRIORITY = ["stressed", "frustrated", "tired", "motivated", "okay"]

FATIGUE_WORDS = re.compile(
    # "tired of X" means fed up (frustrated), not sleepy
    r"\b(?:tired(?!\s+of)|exhausted|sleepy|drained|burn(?:ed|t)[ -]?out|(?:no|zero|low) energy|"
    r"can'?t focus|wiped out|knackered|fried|brain ?dead|running on (?:no|zero|little) sleep|stayed up|"
    r"all[- ]nighter|need (?:a )?nap)\b"
    # 累 but not 累積/累計 (accumulate) or 連累/拖累 (drag down)
    r"|(?<![積积連连拖])累(?![積积計计贅赘])|睏|困了|想睡|沒力|没力|沒精神|没精神|熬夜|爆肝|精神不濟|精神不济|沒電|没电",
    re.IGNORECASE,
)


def collapse(emotion_ids: list[int]) -> str:
    """GoEmotions label ids of one comment -> one of STATES."""
    states = {EMOTION_TO_STATE[GOEMOTIONS[i]] for i in emotion_ids}
    return next(s for s in PRIORITY if s in states)


def checkin_state(energy: int, stress: int) -> str:
    """One-tap check-in (both 1-5) -> state. Stress first: it changes the advice the most."""
    if not (1 <= energy <= 5 and 1 <= stress <= 5):
        raise ValueError("energy and stress must be 1-5")
    if stress >= 4:
        return "stressed"
    if energy <= 2:
        return "tired"
    if energy >= 4 and stress <= 2:
        return "motivated"
    return "okay"
