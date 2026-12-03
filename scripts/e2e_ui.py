"""End-to-end check of the web app in a phone-sized browser (Phase 3).

Drives the real UI like a new classmate would: sign up -> upload two lecture PDFs -> check-in -> a quiz
round -> chat with citations (English + 中文) -> progress -> today's reviews, nudges and wins -> 中文 /
mixed -> dark mode -> 404 -> sign out / in -> an expired session -> delete the account. Saves a screenshot
of every screen and fails on any browser console error or uncaught exception (except the 401s that the
expired-session and wrong-password steps cause on purpose). Works with AUTH_REQUIRED=true (the beta).

Needs the API on :8000 and the web app on :3000, e.g.
    uv run uvicorn api.main:app --port 8000            (a throwaway DATABASE_URL is a good idea)
    cd app && npm run build && npx next start -p 3000
then
    uv run --with playwright python scripts/e2e_ui.py --shots reports/figures/ui

Uses Microsoft Edge or Chrome if installed (no browser download), else Playwright's Chromium.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
PHONE = {"width": 390, "height": 844}


def api(base: str, method: str, path: str, body: dict | None = None, token: str | None = None) -> dict:
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


class Run:
    def __init__(self, page: Page, shots: Path | None):
        self.page, self.shots, self.errors, self.steps = page, shots, [], []
        self.allow_401 = False  # set during steps that cause a 401 on purpose
        self.http: list[str] = []  # failed requests, to say which URL a "Failed to load resource" was
        self.expected_404: set[str] = set()
        page.on("console", self._console)
        page.on("response", lambda r: r.status >= 400 and self.http.append(f"{r.status} {r.url}"))
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))

    def _console(self, m) -> None:
        if m.type == "error" and not (self.allow_401 and "status of 401" in m.text):
            self.errors.append(f"console: {m.text}")

    def shot(self, name: str) -> None:
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(self.shots / f"{name}.png"), full_page=True)

    def step(self, name: str) -> None:
        self.steps.append(name)
        print(f"  ✓ {name}", flush=True)


def big_pdf(path: Path, mb: float = 20.0, pages: int = 40) -> Path:
    """A lecture-like PDF of about `mb` MB (text on every page + an incompressible image): real lecture
    PDFs are often 10-30 MB, and the app's proxy used to fail above 10 MB."""
    import os

    import pymupdf

    doc = pymupdf.open()
    side = int(((mb * 1e6 / pages) / 3) ** 0.5)
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((60, 60), f"Lecture 9 - Feedback amplifiers, part {i + 1}", fontsize=18)
        page.insert_text((60, 100), f"Loop gain T = A*beta; slide {i + 1} of the feedback chapter.", fontsize=11)
        page.insert_image(pymupdf.Rect(60, 220, 540, 700),
                          pixmap=pymupdf.Pixmap(pymupdf.csRGB, side, side, os.urandom(side * side * 3), False))
    doc.save(str(path), deflate=False)
    return path


def launch(p):
    for channel in ("msedge", "chrome", None):
        try:
            return p.chromium.launch(channel=channel) if channel else p.chromium.launch()
        except Exception:
            continue
    raise SystemExit("no Chromium-based browser found (install one or run `playwright install chromium`)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:3000")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--shots", type=Path, default=None, help="folder for screenshots")
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()
    name = f"Ryl {uuid.uuid4().hex[:4]}"
    t0 = time.perf_counter()

    with sync_playwright() as p:
        browser = launch(p) if not args.headed else p.chromium.launch(headless=False)
        ctx = browser.new_context(viewport=PHONE, device_scale_factor=2, is_mobile=True, has_touch=True,
                                  locale="en-US", timezone_id="Asia/Taipei")
        page = ctx.new_page()
        page.set_default_timeout(60_000)
        run = Run(page, args.shots)

        # 1. first visit -> welcome -> sign up (M10: accounts)
        page.goto(args.base)
        page.wait_for_url(re.compile(r"/welcome"))
        expect(page.get_by_role("heading", level=1)).to_contain_text("study buddy")
        username, password = name.lower().replace(" ", "-"), "correct horse battery"
        page.get_by_label("What should I call you?").fill(name)
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("checkbox").check()  # Phase 4: consent to the answer log being used for retraining
        run.shot("01_welcome")
        page.get_by_role("button", name="Create my account").click()
        page.wait_for_url(re.compile(r"/$"))
        expect(page.get_by_text("First, feed me your notes")).to_be_visible()
        run.shot("02_today_new_user")
        user_id = page.evaluate("JSON.parse(localStorage.getItem('sb.session')).userId")
        token = page.evaluate("JSON.parse(localStorage.getItem('sb.session')).token || null")
        run.step(f"signed in as {user_id!r}; new user sees the upload card")

        # 2. upload two lecture PDFs (each gets its quiz questions right away)
        page.get_by_role("link", name=re.compile("Upload a lecture PDF")).click()
        page.wait_for_url(re.compile(r"/me"))
        for pdf, course in (("opamp.pdf", "EE2xxx Electronics"), ("laplace.pdf", "Signals")):
            page.get_by_placeholder(re.compile("Course")).fill(course)
            page.locator("input[type=file]").set_input_files(str(SAMPLES / pdf))
            expect(page.get_by_text(re.compile(r"Done: \d+ pages, \d+ questions"))).to_be_visible(timeout=120_000)
        expect(page.locator("#notes li")).to_have_count(2)
        run.shot("03_me_notes")
        run.step("uploaded 2 PDFs; questions generated")

        # 2b. M9 check-in: "How's your brain today?" -> dead battery -> a 5-minute quick review
        #     (after midnight the coach's sleep rule wins: a dead battery at 2 am means "go to bed")
        page.goto(args.base)
        expect(page.get_by_text("How's your brain today?")).to_be_visible()
        page.get_by_role("button", name="1/5 dead").click()
        expect(page.get_by_text(re.compile("🪫")).first).to_be_visible()
        late_night = datetime.now(ZoneInfo("Asia/Taipei")).hour < 5
        if late_night:
            expect(page.get_by_text("☕ Break first")).to_be_visible()
        else:
            expect(page.get_by_text("⚡ 5-min quick review · 3 questions")).to_be_visible()
            expect(page.get_by_role("link", name=re.compile("Start 5-min session"))).to_have_attribute(
                "href", "/quiz?n=3")
        expect(page.get_by_text("How's your brain today?")).to_have_count(0)  # once a day
        run.shot("03b_today_checkin")
        run.step("check-in: dead battery -> " + ("sleep (it's after midnight)" if late_night
                                                 else "5-min quick review (3 questions)"))

        # 3. a quiz round: answer every question (first option / a short text), feedback, summary
        page.goto(f"{args.base}/quiz?n=5")
        answered, reactions = 0, []
        while True:
            next_btn = page.get_by_role("button", name=re.compile("^(Next|See results)$"))
            q_text = page.get_by_text(re.compile(r"^Question \d+ of \d+$"))
            expect(q_text).to_be_visible()
            expect(page.get_by_text(re.compile("Why this one:"))).to_be_visible()  # M10: the queue explains itself
            if page.get_by_placeholder("Type your answer…").count():
                page.get_by_placeholder("Type your answer…").fill("the output follows the input")
                page.get_by_role("button", name="Check").click()
            else:
                page.locator("ul button").first.click()
            expect(next_btn).to_be_visible()
            expect(page.get_by_text("Recall now")).to_be_visible()
            expect(page.get_by_text(re.compile("I'll bring this back|I won't ask this again"))).to_be_visible()
            reactions.append(page.locator("[aria-live=polite] .text-lg").first.inner_text())
            answered += 1
            if answered == 1:
                run.shot("04_quiz_feedback")
            label = next_btn.inner_text()
            next_btn.click()
            if label == "See results":
                break
        expect(page.get_by_text(re.compile(r"\d+ / 5 right"))).to_be_visible()
        run.shot("05_quiz_summary")
        page.goto(f"{args.base}/progress")
        expect(page.get_by_role("link", name="1-day streak")).to_be_visible()  # M10: the streak in the header
        run.step(f"quiz round: {answered} answers logged, summary shown; buddy said: {reactions[:2]}")

        # 4. chat: 中文 question on English slides, then English -> cited answers
        page.goto(f"{args.base}/chat")
        box = page.get_by_placeholder(re.compile("Ask your notes"))
        box.fill("什麼是虛短路？")
        box.press("Enter")
        expect(page.get_by_role("button", name=re.compile(r"^\[1\] .+ · p\. \d+"))).to_be_visible()
        box.fill("What is slew rate?")
        box.press("Enter")
        expect(page.locator("ol > li")).to_have_count(4)
        page.get_by_role("button", name=re.compile(r"^\[1\]")).last.click()
        expect(page.locator("blockquote").last).to_be_visible()
        run.shot("06_chat")
        run.step("chat answers cite pages (en + 中文); quote opens")

        # 5. seed a few older answers (as if studied last week) so the forgetting model has reviews to show
        concepts = api(args.api, "GET", f"/concepts?user_id={user_id}", token=token)["items"]
        now = datetime.now(UTC)
        for i, c in enumerate(concepts[:6]):
            for k, correct in enumerate((True, i % 2 == 0, False)):
                api(args.api, "POST", "/log_answer", {
                    "user_id": user_id, "concept_id": c["concept_id"], "correct": correct, "response_time": 9.0,
                    "timestamp": (now - timedelta(days=9 - k * 2, hours=i)).isoformat()}, token=token)
        # ... and a comeback today on the last of them: 3 right in a row after last week's miss (a "finally" win)
        for k in range(3):
            api(args.api, "POST", "/log_answer", {
                "user_id": user_id, "concept_id": concepts[5]["concept_id"], "correct": True, "response_time": 5.0,
                "timestamp": (now - timedelta(minutes=30 - k * 10)).isoformat()}, token=token)

        # 6. progress: stat tiles + mastery per topic
        page.goto(f"{args.base}/progress")
        expect(page.get_by_text("Mastery by topic")).to_be_visible()
        expect(page.get_by_role("meter").first).to_be_visible()
        page.get_by_text("How I know this").click()
        expect(page.get_by_text(re.compile("Bayesian Knowledge Tracing updates it"))).to_be_visible()
        run.shot("07_progress")
        run.step(f"progress shows {page.get_by_role('meter').count()} mastery meters")

        # 7. today: the coach's plan + today's reviews; a review opens a one-topic quiz
        page.goto(args.base)
        expect(page.get_by_text("Buddy's plan for right now")).to_be_visible()
        expect(page.get_by_text("Today's reviews")).to_be_visible()
        expect(page.get_by_role("link", name="Review").first).to_be_visible()
        expect(page.get_by_text(re.compile(r"chance you'll forget it by")).first).to_be_visible()  # nudge + its why
        expect(page.get_by_role("link", name=re.compile("2-min review")).first).to_be_visible()
        expect(page.get_by_text(re.compile("in a row|mastered|Still remembered")).first).to_be_visible()  # a win
        run.shot("08_today")
        page.get_by_role("link", name="Review").first.click()
        page.wait_for_url(re.compile(r"/quiz\?concept="))
        expect(page.get_by_role("heading", level=1)).to_contain_text("Review:")
        run.step("today shows the coach + due reviews; Review opens a one-topic quiz")

        # 7b. M9 language: 中文, then mixed; the buddy's lines and the UI follow
        page.goto(f"{args.base}/me")
        page.get_by_role("radio", name="中文").click()
        page.goto(args.base)
        expect(page.get_by_role("link", name="今天")).to_be_visible()
        expect(page.get_by_text(re.compile("忘記的機率")).first).to_be_visible()
        run.shot("10_today_zh")
        page.goto(f"{args.base}/me")
        page.get_by_role("radio", name="中英混合").click()
        page.goto(args.base)
        expect(page.get_by_text(re.compile("的機率會忘記")).first).to_be_visible()
        run.shot("11_today_mixed")
        page.goto(f"{args.base}/me")
        page.get_by_role("radiogroup", name="語言").get_by_role("radio", name="自動").click()
        expect(page.get_by_role("heading", name="Me")).to_be_visible()
        # auto follows how you write: mostly 中文 in chat -> the buddy switches to 中文
        page.goto(f"{args.base}/chat")
        expect(page.locator("ol > li").first).to_be_visible()  # the earlier chat is still in this tab
        n0 = page.locator("ol > li").count()
        for i, q in enumerate(("op-amp 的增益是多少？", "什麼是迴轉率？")):
            page.get_by_placeholder(re.compile("Ask your notes")).fill(q)
            page.get_by_placeholder(re.compile("Ask your notes")).press("Enter")
            expect(page.get_by_text("Reading your notes…")).to_have_count(0)  # the spinner is a list item too
            expect(page.locator("ol > li")).to_have_count(n0 + 2 * (i + 1))  # question + answer
        page.goto(args.base)
        expect(page.get_by_text(re.compile("忘記的機率")).first).to_be_visible()
        expect(page.get_by_role("link", name="Today")).to_be_visible()  # the app's own text stays English
        run.step("language: 中文 and mixed lines on Today; auto follows how you write in chat")

        # 8. dark mode, set on the Me screen, survives a reload with no white flash
        page.goto(f"{args.base}/me")
        page.get_by_role("radio", name=re.compile("Dark")).click()
        page.goto(args.base)
        assert page.evaluate("document.documentElement.dataset.theme") == "dark"
        expect(page.get_by_text("Buddy's plan for right now")).to_be_visible()
        run.shot("09_today_dark")
        run.step("dark mode persists across reloads")

        # 9. M10 polish: a 404 in the buddy's voice; sign out and back in (the data is still there)
        run.expected_404.add(f"{args.base}/no-such-page")
        page.goto(f"{args.base}/no-such-page")
        expect(page.get_by_text("This page skipped class")).to_be_visible()
        page.goto(f"{args.base}/me")
        page.get_by_role("button", name="Sign out").click()
        page.wait_for_url(re.compile(r"/welcome"))
        page.get_by_role("tab", name="Log in").click()
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").last.click()
        page.wait_for_url(re.compile(r"/$"))
        expect(page.get_by_text("First, feed me your notes")).to_have_count(0)  # the PDFs are still there
        run.step("404 page; sign out + log in again keeps the data")

        # 10. an expired token -> back to the login screen with a note (the API's 401 is expected here)
        run.allow_401 = True
        page.evaluate("""() => { const s = JSON.parse(localStorage.getItem('sb.session'));
                                 s.token = 'expired-token'; localStorage.setItem('sb.session', JSON.stringify(s)); }""")
        page.goto(f"{args.base}/progress")
        page.wait_for_url(re.compile(r"/welcome"))
        expect(page.get_by_text("Your session ended")).to_be_visible()
        run.shot("12_session_expired")
        page.get_by_role("tab", name="Log in").click()
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill("wrong password!")
        page.get_by_role("button", name="Log in").last.click()
        expect(page.get_by_text("Wrong username or password")).to_be_visible()
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").last.click()
        page.wait_for_url(re.compile(r"/$"))
        # a session from before accounts existed (no token) can't work with AUTH_REQUIRED: back to login too
        page.evaluate("""() => localStorage.setItem('sb.session', JSON.stringify({userId: 'old-name', name: 'Old'}))""")
        page.goto(f"{args.base}/progress")
        page.wait_for_url(re.compile(r"/welcome"))
        page.get_by_role("tab", name="Log in").click()
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").last.click()
        page.wait_for_url(re.compile(r"/$"))
        run.step("expired session -> login screen says so; wrong password is caught; old token-less session too")

        # 10b. a 20 MB lecture PDF uploads through the app (the proxy used to cut bodies at 10 MB)
        import tempfile

        big = big_pdf(Path(tempfile.mkdtemp()) / "lecture9.pdf")
        page.goto(f"{args.base}/me")
        page.locator("input[type=file]").set_input_files(str(big))
        expect(page.get_by_text(re.compile(r"Done: 40 pages, \d+ questions"))).to_be_visible(timeout=180_000)
        run.step(f"a {big.stat().st_size / 1e6:.0f} MB PDF uploads through the app")

        # 10c. Phase 4 beta feedback: helpful? annoying? too casual?
        page.goto(f"{args.base}/me#feedback")
        page.get_by_role("radio", name="Helpful? 4/5").click()
        page.get_by_role("radio", name="Annoying? 2/5").click()
        page.get_by_role("radio", name="just right").click()
        page.get_by_label("Anything else? (optional)").fill("the nudges are useful")
        page.get_by_role("button", name="Send").click()
        expect(page.get_by_text("Thanks! 🙏 Got it.")).to_be_visible()
        run.step("beta feedback sent from the Me screen")

        # 11. delete the account: everything goes, the login no longer works
        page.goto(f"{args.base}/me")
        page.get_by_role("button", name="Delete my account").click()
        page.get_by_role("button", name="Yes, delete everything").click()
        page.wait_for_url(re.compile(r"/welcome"))
        page.get_by_role("tab", name="Log in").click()
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").last.click()
        expect(page.get_by_text("Wrong username or password")).to_be_visible()
        run.allow_401 = False
        run.step("account deleted: the login is gone")

        browser.close()

    # the browser logs "Failed to load resource: 404" for the 404 page itself: allowed once per such page
    unexpected_404 = [h for h in run.http if h.startswith("404 ") and h[4:] not in run.expected_404]
    errors, allowed_404 = [], len(run.expected_404)
    for e in run.errors:
        if "status of 404" in e and allowed_404 and not unexpected_404:
            allowed_404 -= 1
            continue
        errors.append(e)
    if errors:
        print("failed requests:", *run.http, sep="\n  ")
    print(f"\n{len(run.steps)} steps passed in {time.perf_counter() - t0:.0f} s; browser errors: {len(errors)}")
    for e in errors:
        print("  ✗", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
