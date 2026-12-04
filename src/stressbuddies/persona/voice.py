"""The buddy's voice (Phase 3, M9): picks a line from lines.toml in the user's language and fills in the
real numbers. Claude's personality lives in persona.md (one file, easy to tune); everything the buddy says
without Claude (greetings, nudges, praise, the coach's plan, offline chat lines) lives in lines.toml.

Languages: "en", "zh" (繁體中文) and "mixed" (中文 with English technical terms). "auto" follows how the
user writes (stressbuddies.notes.text.language), falling back to the app's language.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Callable, Iterable
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from stressbuddies.notes.text import language

HERE = Path(__file__).parent
LANGS = ("en", "zh", "mixed")
LANG_PREFERENCE = {
    "en": "Language preference: always reply in English.",
    "zh": "Language preference: always reply in 繁體中文 (Taiwan usage).",
    "mixed": "Language preference: reply in 中文 mixed with English technical terms, the way NTHU students talk.",
}
WEEKDAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "zh": ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@lru_cache(maxsize=1)
def lines() -> dict[str, dict[str, list[str]]]:
    """lines.toml flattened: "coach.r2" -> {"en": [...], "zh": [...], "mixed": [...]}."""
    raw = tomllib.loads((HERE / "lines.toml").read_text(encoding="utf-8"))
    out: dict[str, dict[str, list[str]]] = {}

    def walk(prefix: str, node: dict) -> None:
        if set(node) & set(LANGS):
            out[prefix] = {k: v if isinstance(v, list) else [v] for k, v in node.items()}
            return
        for k, v in node.items():
            walk(f"{prefix}.{k}" if prefix else k, v)

    walk("", raw)
    return out


@lru_cache(maxsize=1)
def persona_prompt() -> str:
    return (HERE / "persona.md").read_text(encoding="utf-8").strip()


def system_prompt(task: str, lang_choice: str | None = "auto") -> str:
    """Claude's system prompt: the persona + the task's own rules (+ a fixed language, if the user chose one)."""
    parts = [persona_prompt(), task.strip()]
    if lang_choice in LANGS:
        parts.append(LANG_PREFERENCE[lang_choice])
    return "\n\n".join(parts)


def resolve_lang(choice: str | None, text: str | None = None, fallback: str = "en") -> str:
    """en / zh / mixed. A fixed choice wins; "auto" follows the text the user wrote."""
    if choice in LANGS:
        return choice
    detected = language(text) if text else "none"
    return detected if detected in LANGS else (fallback if fallback in LANGS else "en")


def say(key: str, lang: str, seed: str = "", **values) -> str:
    """One line in `lang`. With a seed (e.g. user + day) the variant is stable for that seed, so the screen
    doesn't change on every reload, but tomorrow sounds a little different."""
    variants = lines()[key][lang if lang in LANGS else "en"]
    i = int(hashlib.sha1(f"{seed}|{key}".encode()).hexdigest(), 16) % len(variants) if seed else 0
    return variants[i].format(**values)


def pct(x: float) -> str:
    return f"{round(100 * float(x))}%"


def joiner(lang: str) -> str:
    return ", " if lang == "en" else "、"


def names_list(ids: Iterable[str], name: Callable[[str], str], lang: str, k: int = 3) -> str:
    ids = list(ids)
    if not ids:
        return say("coach.weakest", lang)
    text = joiner(lang).join(name(c) for c in ids[:k])
    return text + (" …" if len(ids) > k else "")


def day_label(target: date, today: date, lang: str) -> str:
    """"today", "tomorrow", "Friday" (this week), "Dec 20" (later); in 中文: 今天 / 明天 / 週五 / 12/20."""
    days = (target - today).days
    zh = lang != "en"
    if days <= 0:
        return say("exam.today", lang)
    if days == 1:
        return say("exam.tomorrow", lang)
    if days < 7:
        return WEEKDAYS["zh" if zh else "en"][target.weekday()]
    return f"{target.month}/{target.day}" if zh else f"{MONTHS[target.month - 1]} {target.day}"


def exam_phrase(days: float | None, lang: str) -> str:
    if days is None:
        return ""
    d = max(0, round(days))
    return say("exam.today", lang) if d == 0 else say("exam.tomorrow", lang) if d == 1 else say("exam.days", lang, n=d)


def greeting(hour: int, name: str, lang: str, seed: str) -> str:
    part = "night" if hour < 5 else "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
    fallback = "friend" if lang == "en" else "同學"
    return say(f"greeting.{part}", lang, seed, name=name or fallback)


def headline(progress: dict, lang: str) -> str:
    """The week in one kind sentence (the API's /progress headline, but in the buddy's voice)."""
    week, last = progress["week"], progress["last_week"]
    change = progress.get("accuracy_change_pct")
    if week["answers"] == 0:
        text = say("headline.none", lang)
    elif progress["trend"]["label"] == "plateau":
        text = say("headline.plateau", lang)
    elif change is not None and change >= 5:
        text = say("headline.up", lang, pct=f"{change:.0f}%", from_pct=pct(last["accuracy"]),
                   to_pct=pct(week["accuracy"]))
    elif change is not None and change <= -5:
        text = say("headline.down", lang, from_pct=pct(last["accuracy"]), to_pct=pct(week["accuracy"]))
    elif week["accuracy"] is not None:
        text = say("headline.steady", lang, acc=pct(week["accuracy"]))
    else:
        text = say("headline.few", lang, n=week["answers"])
    if progress.get("streak_days", 0) >= 3:
        text += " · " + say("headline.streak", lang, n=progress["streak_days"])
    return text


def checkin_reply(energy: int, stress: int | None, lang: str, seed: str = "") -> str:
    if stress is not None and stress >= 4:
        return say("checkin.stressed", lang, seed)
    if energy <= 2:
        return say("checkin.dead", lang, seed)
    return say("checkin.full" if energy >= 4 else "checkin.meh", lang, seed)


QUICK_MINUTES, QUICK_QUESTIONS = 5, 3


def questions_for(minutes: int | None) -> int:
    """Quiz length for a session: about two minutes a question, 3 to 20 questions."""
    return max(3, min(20, round((minutes or 10) / 2)))


def session_plan(rec: dict, energy: int | None, lang: str) -> dict:
    """The check-in sets the session length (plan: "5-min quick review vs. full quiz")."""
    if rec["kind"] in ("break", "support"):
        return {"kind": rec["kind"], "minutes": None, "questions": 0,
                "label": say("session.break", lang) if rec["kind"] == "break" else ""}
    if energy is not None and energy <= 2:
        return {"kind": "quick", "minutes": QUICK_MINUTES, "questions": QUICK_QUESTIONS,
                "label": say("session.quick", lang, q=QUICK_QUESTIONS)}
    minutes = rec.get("minutes") or 25
    q = questions_for(minutes)
    return {"kind": "full", "minutes": minutes, "questions": q,
            "label": say("session.full", lang, minutes=minutes, q=q)}


def switched(rec: dict) -> bool:
    """True when the shown method is not the rule's (bandit coach, Phase 4c)."""
    return (rec.get("policy") in ("explore", "bandit") and rec.get("rule_method") is not None
            and rec.get("method") != rec.get("rule_method") and f"method_short.{rec.get('method')}" in lines())


def coach_line(rec: dict, inputs: dict, lang: str, name: Callable[[str], str]) -> str:
    """The coach's suggestion (stressbuddies/coach.py picks the rule) in the buddy's voice."""
    rule = rec["rule"]
    focus = rec.get("focus") or []
    if switched(rec):  # Phase 4c: exploration or the learned policy changed the rule's method
        key = "coach.try" if rec["policy"] == "explore" else "coach.learned"
        return say(key, lang, method=say(f"method_short.{rec['method']}", lang), minutes=rec.get("minutes") or 25,
                   focus=names_list(focus, name, lang))
    if rule == 0 or f"coach.r{rule}" not in lines():
        return rec["message"]
    return say(f"coach.r{rule}", lang, focus=names_list(focus, name, lang), n=len(focus),
               hour=inputs.get("local_hour", 0), exam=exam_phrase(inputs.get("days_until_exam"), lang))


# coach.py's `then` texts -> lines.toml keys (unknown texts are shown as they are)
THEN_KEYS = {"5-minute walk": "then.walk5", "5 minutes of music": "then.music5",
             "rest: music or a short nap": "then.rest", "a proper break": "then.proper",
             "5-minute break": "then.break5", "10-minute break": "then.break10",
             "5-minute break between rounds": "then.between"}


def _mood(state: str, lang: str) -> str:
    return say(f"mood.{state}", lang) if f"mood.{state}" in lines() else state


def plan_reasons(rec: dict, inputs: dict, lang: str) -> list[str]:
    """Why the coach picked this rule, in the user's language (coach.py's own reasons are English)."""
    rule, days = rec["rule"], inputs.get("days_until_exam")
    mood = say("reason.mood", lang, mood=_mood(inputs.get("mood", "okay"), lang))
    exam = say("reason.exam", lang, exam=exam_phrase(days, lang)) if days is not None else None
    trend = inputs.get("trend", "")
    by_rule = {
        1: [say("reason.hour", lang, hour=f"{inputs.get('local_hour', 0):02d}"), mood],
        2: [mood, exam],
        3: [mood, exam or say("reason.no_exam", lang)],
        4: [mood, say("reason.no_exam_week", lang)],
        5: [mood, exam],
        6: [mood],
        7: [say("reason.trend", lang, trend=say(f"trend.{trend}", lang) if f"trend.{trend}" in lines() else trend)],
        8: [exam],
        9: [say("reason.fading", lang, n=len(rec.get("focus") or []))],
        10: [mood],
        11: [say("reason.default", lang)],
    }
    out = [r for r in by_rule.get(rule, rec.get("reasons", [])) if r]
    if switched(rec):
        out.append(say("reason.explore" if rec["policy"] == "explore" else "reason.learned", lang))
    return out


def localize_plan(rec: dict, inputs: dict, lang: str, name: Callable[[str], str]) -> dict:
    """The coach's recommendation with every text the screen shows in the user's language."""
    method = rec.get("method")
    then = rec.get("then")
    return {**rec, "message": coach_line(rec, inputs, lang, name),
            "reasons": plan_reasons(rec, inputs, lang) if rec["rule"] else rec.get("reasons", []),
            "method_name": say(f"method.{method}", lang) if method and f"method.{method}" in lines()
            else rec.get("method_name"),
            "then": say(THEN_KEYS[then], lang) if then in THEN_KEYS else then}


def local_now(at: datetime, tz: str) -> datetime:
    from zoneinfo import ZoneInfo

    return at.astimezone(ZoneInfo(tz))
