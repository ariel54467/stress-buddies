"""Coach / recommender (Phase 1b, M5d): mood + progress + forgetting + days until the exam ->
ONE suggestion: a study method with a session length, or a break.

Rules are checked top to bottom and the first match wins; every answer says which rule fired and why, so the
UI can explain it. Phase 4c (stressbuddies/bandit.py) may then swap the study METHOD of rules 2-11 (exploration
or a learned policy, see switch_method); the situation-based parts (length, focus, break) stay the rule's.

    0  serious distress in chat          -> no study tips: support message + contacts
    1  past midnight and tired           -> break: sleep
    2  stressed, exam within 2 days      -> 15 min interleaved mock questions, then a short walk
    3  stressed, exam further away       -> one 25-min Pomodoro on one weak spot, then music
    4  tired, no exam within a week      -> 10-min flashcard review, then rest
    5  tired, exam within a week         -> 15-min flashcards on what's fading, then a break
    6  frustrated                        -> 20 min of worked examples, then a 5-min walk
    7  progress plateau or decline       -> 20-min Feynman explain-back on the stuck concept
    8  exam within 3 days                -> 45-min interleaved mock exam
    9  5+ concepts fading                -> 15-min flashcards (review queue, max 10 a day)
    10 motivated                         -> two 25-min Pomodoros on new / weak material
    11 otherwise                         -> one 25-min Pomodoro: reviews first, then the weakest concept

Flashcard focus = lowest predicted recall first, capped at DAILY_REVIEW_CAP: this is the "priority
queue + daily cap" fix for the forgetting model's flat curves (see the M2/M3 report).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

METHODS = {
    "pomodoro": "Pomodoro (25 min focus, 5 min break)",
    "feynman": "Feynman explain-back (teach it in your own words)",
    "flashcards": "Flashcards / quick recall",
    "worked_examples": "Worked examples (study a solved problem, then try a twin)",
    "mock_exam": "Interleaved mock exam questions",
}
BREAKS = {"walk": "a short walk", "music": "music and a stretch", "sleep": "sleep"}
DAILY_REVIEW_CAP = 10
FADING = 0.9  # p_recall_now below this = fading (the plan's 90% rule)
LATE_HOURS = range(0, 5)


@dataclass
class CoachInput:
    mood: str = "okay"  # motivated / okay / tired / stressed / frustrated (from mood fusion)
    distress: bool = False  # from the separate distress check on the latest message
    trend: str = "not enough data"  # from progress tracking
    days_until_exam: float | None = None
    local_hour: int = 12
    reviews: list[dict] = field(default_factory=list)  # [{concept_id, p_recall_now}] from the forgetting model
    weak_spots: list[dict] = field(default_factory=list)  # [{concept_id, score}] (mastery x exam weight)
    mastery: list[dict] = field(default_factory=list)  # [{concept_id, mastery}] from BKT


@dataclass
class Recommendation:
    rule: int
    kind: str  # support | break | study
    method: str | None = None
    minutes: int | None = None
    break_type: str | None = None
    then: str | None = None
    focus: list[str] = field(default_factory=list)
    message: str = ""
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["method_name"] = METHODS.get(self.method) if self.method else None
        return d


def _fading(x: CoachInput) -> list[str]:
    items = sorted((r for r in x.reviews if r["p_recall_now"] < FADING), key=lambda r: r["p_recall_now"])
    return [r["concept_id"] for r in items[:DAILY_REVIEW_CAP]]


def _weakest(x: CoachInput, n: int = 1) -> list[str]:
    if x.weak_spots:
        ranked = sorted(x.weak_spots, key=lambda r: -r["score"])
    else:
        ranked = sorted(x.mastery, key=lambda r: r["mastery"])
    return [r["concept_id"] for r in ranked[:n]]


def _names(concepts: list[str]) -> str:
    return ", ".join(concepts[:3]) + (" ..." if len(concepts) > 3 else "") if concepts else "your weakest topics"


SHORT = {"flashcards": "flashcards", "pomodoro": "Pomodoro focus", "mock_exam": "mixed mock exam questions",
         "worked_examples": "worked examples", "feynman": "Feynman explain-back"}


def switch_method(rec: dict, method: str, policy: str) -> dict:
    """The recommendation with another study method (Phase 4c: exploration or the learned bandit policy).
    Same session length, focus and break: those come from the student's situation, not from the method."""
    if method == rec.get("method") or method not in METHODS:
        return rec
    why = ("trying a different method, to learn what works for you" if policy == "explore"
           else "what worked best in this situation")
    lead = "Let's try something different today: " if policy == "explore" else ""
    minutes, focus = rec.get("minutes") or 25, _names(rec.get("focus") or [])
    return {**rec, "method": method, "method_name": METHODS[method],
            "message": f"{lead}{minutes} minutes of {SHORT[method]} on {focus}.",
            "reasons": [*rec.get("reasons", []), why]}


def recommend(x: CoachInput) -> Recommendation:
    exam = x.days_until_exam
    exam_txt = "" if exam is None else f"exam in {exam:.0f} day{'s' if round(exam) != 1 else ''}"
    fading = _fading(x)

    if x.distress:
        return Recommendation(0, "support", message="Studying can wait. Let's talk, and here is who can help "
                              "right now.", reasons=["the last message sounded like serious distress"])
    if x.local_hour in LATE_HOURS and x.mood == "tired":
        return Recommendation(1, "break", break_type="sleep",
                              message="It's late and you're running on empty. Sleep now: your brain "
                                      "files today's material overnight.",
                              reasons=[f"it's {x.local_hour:02d}:00", "mood: tired"])
    if x.mood == "stressed" and exam is not None and exam <= 2:
        focus = _weakest(x, 5)
        return Recommendation(2, "study", "mock_exam", 15, "walk", "5-minute walk", focus,
                              f"Short and sharp: 15 minutes of mixed mock questions on {_names(focus)}, "
                              f"then a walk.", ["mood: stressed", exam_txt])
    if x.mood == "stressed":
        focus = _weakest(x, 1)
        return Recommendation(3, "study", "pomodoro", 25, "music", "5 minutes of music",
                              focus, f"One calm 25-minute Pomodoro on {_names(focus)}. Just one.",
                              ["mood: stressed"] + ([exam_txt] if exam_txt else ["no exam soon"]))
    if x.mood == "tired" and (exam is None or exam > 7):
        focus = fading[:5]
        return Recommendation(4, "study", "flashcards", 10, "music", "rest: music or a short nap", focus,
                              "Low battery mode: a 10-minute flashcard round on what's fading, then rest.",
                              ["mood: tired", "no exam this week"])
    if x.mood == "tired":
        focus = fading[:5] or _weakest(x, 3)
        return Recommendation(5, "study", "flashcards", 15, "walk", "a proper break", focus,
                              f"15 minutes of flashcards on {_names(focus)}, then a real break.",
                              ["mood: tired", exam_txt])
    if x.mood == "frustrated":
        focus = _weakest(x, 1)
        return Recommendation(6, "study", "worked_examples", 20, "walk", "5-minute walk", focus,
                              f"Let's stop banging our head on it: walk through a solved {_names(focus)} "
                              f"problem, then try a twin.", ["mood: frustrated"])
    if x.trend in ("plateau", "declining"):
        focus = _weakest(x, 1)
        return Recommendation(7, "study", "feynman", 20, None, "5-minute break", focus,
                              f"Progress has stalled, so switch methods: explain {_names(focus)} to me "
                              f"in your own words.", [f"progress: {x.trend}"])
    if exam is not None and exam <= 3:
        focus = _weakest(x, 5)
        return Recommendation(8, "study", "mock_exam", 45, None, "10-minute break", focus,
                              f"Exam mode: a 45-minute mixed mock exam on {_names(focus)}.", [exam_txt])
    if len(fading) >= 5:
        return Recommendation(9, "study", "flashcards", 15, None, "5-minute break", fading,
                              f"{len(fading)} topics are fading. Quick 15-minute flashcard round, "
                              f"weakest first.", [f"{len(fading)} concepts below {FADING:.0%} recall"])
    if x.mood == "motivated":
        focus = _weakest(x, 2)
        return Recommendation(10, "study", "pomodoro", 50, None, "5-minute break between rounds", focus,
                              f"You're on fire: two 25-minute Pomodoros on {_names(focus)}.", ["mood: motivated"])
    focus = fading[:3] + [c for c in _weakest(x, 2) if c not in fading[:3]]
    return Recommendation(11, "study", "pomodoro", 25, None, "5-minute break", focus,
                          "One 25-minute Pomodoro: due reviews first, then your weakest topic.",
                          ["default plan"])
