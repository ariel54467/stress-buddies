"""The buddy personality (Phase 3, M9): the lines file, language choice, headlines, check-in -> session,
the coach in the buddy's voice, praise from real data and nudges from the forgetting model."""

import re
import string
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from stressbuddies.persona import nudges as nudge_mod
from stressbuddies.persona import voice, wins

T0 = pd.Timestamp("2026-12-04 12:00", tz="UTC")
# common Simplified-only characters: the 中文 lines must be Traditional (Taiwan)
SIMPLIFIED = set("这们说时会学记题习准么为对还没过开关样边让门问间见长东车")


def placeholders(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def test_every_line_has_all_languages_and_the_same_placeholders():
    lines = voice.lines()
    assert len(lines) > 40
    for key, by_lang in lines.items():
        assert set(by_lang) == set(voice.LANGS), key
        expected = placeholders(by_lang["en"][0])
        for lang, variants in by_lang.items():
            assert variants and all(v.strip() for v in variants), (key, lang)
            for v in variants:
                assert placeholders(v) == expected, (key, lang, v)
            if lang != "en":
                bad = SIMPLIFIED & set("".join(variants))
                assert not bad, (key, lang, bad)


def test_resolve_lang_follows_the_user():
    assert voice.resolve_lang("auto", "什麼是虛短路？") == "zh"
    assert voice.resolve_lang("auto", "這題的 ROC 要看 pole 在哪") == "mixed"
    assert voice.resolve_lang("auto", "What is slew rate?") == "en"
    assert voice.resolve_lang("zh", "What is slew rate?") == "zh"  # a fixed choice wins
    assert voice.resolve_lang("auto", None, fallback="mixed") == "mixed"
    assert voice.resolve_lang("klingon", "") == "en"


def test_say_is_stable_per_seed_and_fills_numbers():
    a = voice.say("answer.right", "en", "u1|2026-12-04")
    assert a == voice.say("answer.right", "en", "u1|2026-12-04")
    variety = {voice.say("answer.right", "en", f"u1|day{i}") for i in range(30)}
    assert len(variety) > 1
    assert voice.say("nudge.why", "en", pct="62%", day="Friday") == "62% chance you'll forget it by Friday"


def test_system_prompt_is_persona_plus_task_plus_language():
    p = voice.system_prompt("TASK RULES", "mixed")
    assert p.startswith(voice.persona_prompt()) and "TASK RULES" in p and "English technical terms" in p
    assert "Language preference" not in voice.system_prompt("TASK RULES", "auto")


def _progress(answers=20, acc=0.8, last_acc=0.6, change_pct=None, trend="steady", streak=0):
    change = change_pct if change_pct is not None else (
        None if last_acc is None or acc is None else 100 * (acc - last_acc) / last_acc)
    return {"week": {"answers": answers, "accuracy": acc}, "last_week": {"answers": 20, "accuracy": last_acc},
            "accuracy_change_pct": change, "trend": {"label": trend}, "streak_days": streak}


def test_headlines_are_kind_and_true():
    assert "No answers" in voice.headline(_progress(answers=0, acc=None), "en")
    assert voice.headline(_progress(acc=0.9, last_acc=0.6), "en") == "Scores up 50% this week (60% → 90%) 📈"
    down = voice.headline(_progress(acc=0.4, last_acc=0.75), "en")
    assert "75% → 40%" in down and "Happens to everyone" in down and "down 100%" not in down
    assert "switch methods" in voice.headline(_progress(trend="plateau"), "en")
    assert voice.headline(_progress(acc=0.8, last_acc=None), "en").startswith("80% right")
    assert voice.headline(_progress(answers=4, acc=None, last_acc=None), "en").startswith("4 answers")
    assert voice.headline(_progress(streak=4), "zh").endswith("連續 4 天 🔥")


@pytest.mark.parametrize("energy,stress,key", [(1, 2, "checkin.dead"), (2, 3, "checkin.dead"), (3, 2, "checkin.meh"),
                                              (5, 1, "checkin.full"), (5, 5, "checkin.stressed")])
def test_checkin_reply(energy, stress, key):
    assert voice.checkin_reply(energy, stress, "en") in voice.lines()[key]["en"]


def test_checkin_sets_the_session_length():
    study = {"kind": "study", "minutes": 25}
    assert voice.session_plan(study, 1, "en")["kind"] == "quick"
    assert voice.session_plan(study, 1, "en")["minutes"] == 5 and voice.session_plan(study, 2, "en")["questions"] == 3
    full = voice.session_plan(study, 4, "en")
    assert full == {"kind": "full", "minutes": 25, "questions": 12, "label": "🎯 25-min session · about 12 questions"}
    assert voice.session_plan(study, None, "en")["kind"] == "full"
    assert voice.session_plan({"kind": "break", "minutes": None}, 1, "en")["kind"] == "break"


@pytest.mark.parametrize("lang", voice.LANGS)
def test_every_coach_rule_has_a_buddy_line(lang):
    names = {"c:op-amps": "Op-amps", "c:laplace": "Laplace transform"}.get
    for rule in range(1, 12):
        rec = {"rule": rule, "message": "plain", "focus": ["c:op-amps", "c:laplace"]}
        line = voice.coach_line(rec, {"local_hour": 2, "days_until_exam": 2}, lang, names)
        assert line != "plain" and "{" not in line
        if rule in (2, 3, 5, 6, 7, 8, 10, 11):
            assert "Op-amps" in line
    assert voice.coach_line({"rule": 0, "message": "support text"}, {}, "en", names) == "support text"
    assert voice.coach_line({"rule": 11, "message": "", "focus": []}, {}, "en", names).endswith("your weakest topics.")


def test_day_label():
    today = date(2026, 12, 4)  # a Friday
    assert voice.day_label(today, today, "en") == "today"
    assert voice.day_label(date(2026, 12, 5), today, "zh") == "明天"
    assert voice.day_label(date(2026, 12, 7), today, "en") == "Monday"
    assert voice.day_label(date(2026, 12, 7), today, "mixed") == "週一"
    assert voice.day_label(date(2026, 12, 20), today, "en") == "Dec 20"


# ------------------------------------------------------------------------------------------- wins
def _answers(pattern: str, start=T0 - pd.Timedelta(days=2), step=pd.Timedelta(hours=1)):
    return pd.DataFrame({"timestamp": [start + i * step for i in range(len(pattern))],
                         "correct": [int(c) for c in pattern]})


NAME = {"c:laplace": "Laplace transforms", "c:op": "Op-amps"}.get


def test_reaction_streaks_finally_and_milestones():
    r = wins.reaction(_answers("0111"), "c:laplace", 0.5, 0.8, NAME, "en", "s")
    finally_lines = [v.format(concept="Laplace transforms", n=3) for v in voice.lines()["win.streak_finally"]["en"]]
    assert r["kind"] == "streak" and r["message"] in finally_lines  # wrong answers before the run: "finally"
    assert wins.reaction(_answers("111"), "c:laplace", 0.5, 0.8, NAME, "en", "s")["kind"] == "streak"
    assert wins.reaction(_answers("1111"), "c:laplace", 0.5, 0.8, NAME, "en", "s")["kind"] == "right"  # 4: no repeat
    assert wins.reaction(_answers("10"), "c:laplace", 0.5, 0.4, NAME, "en", "s")["kind"] == "wrong"


def test_reaction_mastered_beats_streak_and_remembered_needs_a_gap():
    assert wins.reaction(_answers("111"), "c:op", 0.93, 0.97, NAME, "en", "s")["kind"] == "mastered"
    gap = _answers("11", step=pd.Timedelta(days=4))
    r = wins.reaction(gap, "c:op", 0.5, 0.6, NAME, "en", "s")
    assert r["kind"] == "remembered" and "4 days" in r["message"]
    assert wins.reaction(_answers("11"), "c:op", 0.5, 0.6, NAME, "en", "s")["kind"] == "right"


def test_recent_wins_from_the_log_and_progress():
    ev = pd.concat([_answers("0111").assign(concept_id="c:laplace"),
                    _answers("111", start=T0 - pd.Timedelta(days=10)).assign(concept_id="c:op")])
    mastery = pd.DataFrame({"concept_id": ["c:laplace", "c:op"], "mastery": [0.8, 0.9], "prev_mastery": [0.7, 0.85]})
    found = wins.recent_wins(ev, mastery, _progress(acc=0.9, last_acc=0.6, streak=4), T0, NAME, "en", "s", k=5)
    kinds = [w.kind for w in found]
    assert kinds == ["streak", "accuracy_up", "study_streak"]  # op-amps' streak is 10 days old: not recent
    assert found[0].concept_id == "c:laplace"
    assert wins.recent_wins(ev.iloc[:0], mastery.iloc[:0], _progress(answers=0, acc=None, last_acc=None), T0, NAME,
                            "en", "s") == []


# ------------------------------------------------------------------------------------------- nudges
def test_horizon_is_the_exam_when_close_else_three_days():
    now = datetime(2026, 12, 4, 4, 0, tzinfo=UTC)  # 12:00 in Taipei
    at, is_exam = nudge_mod.horizon(now, "Asia/Taipei", date(2026, 12, 8))
    assert is_exam and at.isoformat() == "2026-12-08T09:00:00+08:00"
    at, is_exam = nudge_mod.horizon(now, "Asia/Taipei", date(2027, 1, 30))
    assert not is_exam and at == now + timedelta(days=3)
    assert not nudge_mod.horizon(now, "Asia/Taipei", None)[1]


def test_nudges_say_the_chance_of_forgetting_by_a_named_day():
    idx = ["c:laplace", "c:op", "c:fine"]
    now_t = pd.DataFrame({"p_recall": [0.62, 0.85, 0.97], "due": [True, True, False]}, index=idx)
    later = pd.DataFrame({"p_recall": [0.38, 0.80, 0.95]}, index=idx)
    by = datetime(2026, 12, 7, 4, 0, tzinfo=UTC)
    out = nudge_mod.nudges(now_t, later, by, False, date(2026, 12, 4), "Asia/Taipei",
                           lambda c: c.split(":")[1], "en", "s", k=5)
    assert [n["concept_id"] for n in out] == ["c:laplace", "c:op"]  # weakest first; c:fine stays above 90%
    assert out[0]["why"] == "62% chance you'll forget it by Monday" and re.search(r"laplace", out[0]["message"])
    assert out[0]["p_forget_by"] == pytest.approx(0.62)
    assert nudge_mod.nudges(pd.DataFrame(), pd.DataFrame(), by, False, date(2026, 12, 4), "Asia/Taipei",
                            str, "en", "s") == []


# ------------------------------------------------------------------------------- fix/m9-language-leaks
@pytest.mark.parametrize("lang", voice.LANGS)
def test_plan_reasons_and_chips_are_in_the_users_language(lang):
    from stressbuddies.coach import CoachInput, recommend

    inputs = {"mood": "tired", "local_hour": 2, "days_until_exam": 2.0, "trend": "plateau"}
    for x in (CoachInput(mood="tired", local_hour=2), CoachInput(mood="stressed", days_until_exam=1),
              CoachInput(mood="stressed"), CoachInput(mood="tired"), CoachInput(mood="frustrated"),
              CoachInput(trend="plateau"), CoachInput(days_until_exam=2), CoachInput(mood="motivated"),
              CoachInput(reviews=[{"concept_id": f"c{i}", "p_recall_now": 0.5} for i in range(6)]), CoachInput()):
        rec = recommend(x).to_dict()
        plan = voice.localize_plan(rec, {**inputs, "mood": x.mood, "days_until_exam": x.days_until_exam}, lang, str)
        shown = " ".join([plan["message"], *plan["reasons"], plan["method_name"] or "", plan["then"] or ""])
        assert plan["reasons"] and "{" not in shown, (rec["rule"], plan)
        if lang == "zh":  # nothing left in coach.py's English
            assert not re.search(r"\b(mood|exam|break|minute|default plan|recall|Pomodoro|Flashcards)\b", shown), shown
    assert voice.plan_reasons({"rule": 1}, {"local_hour": 2, "mood": "tired"}, "zh") == ["現在 02 點", "心情：累"]
