"""Live check of everything that uses Claude, before the beta (Phase 4 checklist).

    set ANTHROPIC_API_KEY=sk-ant-...            (Windows cmd; `export` on macOS / Linux)
    uv run python scripts/check_claude.py

Runs the real API in-process on a throw-away database with the sample op-amp lecture and checks:
  1. chat in English, 中文 and mixed: mode "claude", every answer cites at least one page, the reply is in
     the question's language, and a question the notes don't cover is said to be not covered
  2. quiz generation on 3 pages: mode "claude", questions survive validation, every one has a concept_id
  3. short-answer grading by Claude: a right and a wrong answer are graded right / wrong
It prints every answer, so you can also judge the buddy's tone (persona.md) by eye. Costs a few cents.
Without credentials it stops with a message (nothing is sent anywhere).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from api.settings import Settings  # noqa: E402
from stressbuddies.notes.llm import credentials_configured  # noqa: E402
from stressbuddies.notes.sample_lectures import build_deck_pdf  # noqa: E402
from stressbuddies.notes.text import cjk_count  # noqa: E402
from stressbuddies.paths import MODELS  # noqa: E402

QUESTIONS = [("en", "What does slew rate limit, and what does it do to a sine wave?"),
             ("zh", "什麼是虛短路？為什麼負回授時可以用？"),
             ("mixed", "inverting amplifier 的 gain 怎麼算？"),
             ("not covered", "How does TCP congestion control work?")]


def main() -> int:
    if not credentials_configured():
        print("no Claude credentials: set ANTHROPIC_API_KEY (or `ant auth login`) and run again")
        return 2
    tmp = Path(tempfile.mkdtemp())
    settings = Settings(database_url=f"sqlite:///{(tmp / 'check.db').as_posix()}", models_dir=MODELS,
                        llm_mode="claude", mood_text_model="lexicon")
    failures: list[str] = []

    def check(ok: bool, what: str) -> None:
        print(("  ✓ " if ok else "  ✗ ") + what)
        if not ok:
            failures.append(what)

    with TestClient(create_app(settings)) as c:
        print("models:", c.get("/health").json()["models"])
        user = "claude-check"
        pdf = build_deck_pdf("opamp", tmp / "opamp.pdf").read_bytes()
        doc = c.post("/documents", data={"user_id": user, "course": "EE2xxx"},
                     files={"file": ("opamp.pdf", pdf, "application/pdf")}).json()

        print("\n1. chat")
        for kind, q in QUESTIONS:
            r = c.post("/chat", json={"user_id": user, "message": q}).json()
            print(f"\n[{kind}] {q}\n{r['answer']}\n  cites: {[(x['page'], x['quote'][:50]) for x in r['citations']]}")
            check(r["mode"] == "claude", f"{kind}: answered by Claude (mode={r['mode']}, note={r.get('note')})")
            if kind == "not covered":
                check(not r["in_notes"], "not covered: recognised as not in the notes")
            else:
                check(len(r["citations"]) >= 1, f"{kind}: cites at least one page")
                zh_share = cjk_count(r["answer"]) / max(1, len(r["answer"]))
                check((zh_share > 0.2) == (kind != "en"), f"{kind}: replies in the question's language")

        print("\n2. quiz generation (pages 4-6)")
        gen = c.post(f"/documents/{doc['id']}/quiz", json={"user_id": user, "pages": [4, 5, 6]}).json()
        print(f"  mode={gen['mode']} questions={gen['n_questions']} rejected={gen['rejected_reasons']} "
              f"note={gen.get('note')}")
        check(gen["mode"] == "claude", "questions written by Claude")
        check(gen["n_questions"] >= 3, "at least 3 questions survive validation")
        items = c.get("/quiz/next", params={"user_id": user, "n": 20}).json()["items"]
        for q in items[:4]:
            print(f"  [{q['kind']}] p.{q['page']} {q['concept_id']}: {q['question']}  {q['options']}")
        check(all(q["concept_id"].startswith("ee2xxx:") for q in items), "every question has a concept_id")

        print("\n3. short-answer grading")
        short = next((q for q in items if q["kind"] == "short"), None)
        if short is None:
            check(False, "a short-answer question to grade (none generated)")
        else:
            bad = c.post("/quiz/answer", json={"user_id": user, "question_id": short["question_id"],
                                                "answer": "the color of the resistor"}).json()
            good = c.post("/quiz/answer", json={"user_id": user, "question_id": short["question_id"],
                                                 "answer": bad["correct_answer"]}).json()
            print(f"  Q: {short['question']}\n  wrong -> {bad['feedback']}\n  right -> {good['feedback']}")
            check(bad["graded_by"] == "claude" and not bad["correct"], "a wrong answer is graded wrong by Claude")
            check(good["correct"], "the reference answer is graded right")

    print(f"\n{'all good' if not failures else f'{len(failures)} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
