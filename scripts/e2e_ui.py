"""End-to-end check of the web app in a phone-sized browser (Phase 3).

Drives the real UI like a new classmate would: sign in -> upload two lecture PDFs -> a quiz round ->
chat with citations (English + 中文) -> progress -> today's reviews -> dark mode. Saves a screenshot of
every screen and fails on any browser console error or uncaught exception.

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
        page.on("console", lambda m: m.type == "error" and self.errors.append(f"console: {m.text}"))
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))

    def shot(self, name: str) -> None:
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(self.shots / f"{name}.png"), full_page=True)

    def step(self, name: str) -> None:
        self.steps.append(name)
        print(f"  ✓ {name}", flush=True)


def launch(p):
    for channel in ("msedge", "chrome", None):
        try:
            return p.chromium.launch(channel=channel) if channel else p.chromium.launch()
        except Exception:  # noqa: BLE001 - try the next browser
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

        # 1. first visit -> welcome -> pick a name
        page.goto(args.base)
        page.wait_for_url(re.compile(r"/welcome"))
        expect(page.get_by_role("heading", level=1)).to_contain_text("study buddy")
        run.shot("01_welcome")
        page.get_by_label("What should I call you?").fill(name)
        page.get_by_role("button", name="Let's go").click()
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

        # 3. a quiz round: answer every question (first option / a short text), feedback, summary
        page.goto(f"{args.base}/quiz?n=5")
        answered = 0
        while True:
            next_btn = page.get_by_role("button", name=re.compile("^(Next|See results)$"))
            q_text = page.get_by_text(re.compile(r"^Question \d+ of \d+$"))
            expect(q_text).to_be_visible()
            if page.get_by_placeholder("Type your answer…").count():
                page.get_by_placeholder("Type your answer…").fill("the output follows the input")
                page.get_by_role("button", name="Check").click()
            else:
                page.locator("ul button").first.click()
            expect(next_btn).to_be_visible()
            expect(page.get_by_text("Recall now")).to_be_visible()
            answered += 1
            if answered == 1:
                run.shot("04_quiz_feedback")
            label = next_btn.inner_text()
            next_btn.click()
            if label == "See results":
                break
        expect(page.get_by_text(re.compile(r"\d+ / 5 right"))).to_be_visible()
        run.shot("05_quiz_summary")
        run.step(f"quiz round: {answered} answers logged, summary shown")

        # 4. chat: English question -> cited answer; 中文 question on English slides
        page.goto(f"{args.base}/chat")
        box = page.get_by_placeholder(re.compile("Ask about your notes"))
        box.fill("What is slew rate?")
        box.press("Enter")
        expect(page.get_by_role("button", name=re.compile(r"^\[1\] .+ · p\. \d+"))).to_be_visible()
        box.fill("什麼是虛短路？")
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

        # 6. progress: stat tiles + mastery per topic
        page.goto(f"{args.base}/progress")
        expect(page.get_by_text("Mastery by topic")).to_be_visible()
        expect(page.get_by_role("meter").first).to_be_visible()
        run.shot("07_progress")
        run.step(f"progress shows {page.get_by_role('meter').count()} mastery meters")

        # 7. today: the coach's plan + today's reviews; a review opens a one-topic quiz
        page.goto(args.base)
        expect(page.get_by_text("Buddy's plan for right now")).to_be_visible()
        expect(page.get_by_text("Today's reviews")).to_be_visible()
        expect(page.get_by_role("link", name="Review").first).to_be_visible()
        run.shot("08_today")
        page.get_by_role("link", name="Review").first.click()
        page.wait_for_url(re.compile(r"/quiz\?concept="))
        expect(page.get_by_role("heading", level=1)).to_contain_text("Review:")
        run.step("today shows the coach + due reviews; Review opens a one-topic quiz")

        # 8. dark mode, set on the Me screen, survives a reload with no white flash
        page.goto(f"{args.base}/me")
        page.get_by_role("radio", name=re.compile("Dark")).click()
        page.goto(args.base)
        assert page.evaluate("document.documentElement.dataset.theme") == "dark"
        expect(page.get_by_text("Buddy's plan for right now")).to_be_visible()
        run.shot("09_today_dark")
        run.step("dark mode persists across reloads")

        browser.close()

    ignored = [e for e in run.errors if "favicon" in e]
    errors = [e for e in run.errors if e not in ignored]
    print(f"\n{len(run.steps)} steps passed in {time.perf_counter() - t0:.0f} s; browser errors: {len(errors)}")
    for e in errors:
        print("  ✗", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
