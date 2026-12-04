"""Run the class beta from one computer (Phase 4): the API + the web app, with sign-in required.

    uv run python scripts/beta_server.py --check     # what's ready and what's missing; starts nothing
    uv run python scripts/beta_server.py             # API on 127.0.0.1:8000, app on 0.0.0.0:3000 (your Wi-Fi)
    uv run python scripts/beta_server.py --tunnel    # + a public https:// address (needs `cloudflared`)

Settings come from the environment and from `.env` in the repo root (see .env.example). The launcher
always sets AUTH_REQUIRED=true and refuses to start without a SIGNUP_CODE (pass --open-signup to allow
anyone with the link). The API only listens on 127.0.0.1: classmates reach it through the app's /api proxy,
so there is one address to share and the API is never exposed by itself. Ctrl+C stops everything.
See docs/beta_guide.md for the whole beta, step by step.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
CONTACTS = ROOT / "src" / "stressbuddies" / "mood" / "support_contacts.json"
CONTACTS_MAX_AGE_DAYS = 30


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines; quotes kept literal inside, ` # comment` after an unquoted value dropped."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if not m or line.lstrip().startswith("#"):
                continue
            value = m[2]
            if value[:1] in ("'", '"') and value[1:].find(value[0]) >= 0:
                value = value[1:1 + value[1:].find(value[0])]  # 'a # b' -> a # b
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].strip()  # x  # note -> x (but not url#frag)
            out[m[1]] = value
    return out


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; this just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def checks(env: dict[str, str], open_signup: bool, tunnel: bool) -> tuple[list[str], list[str]]:
    """(problems that stop the beta, warnings)."""
    problems, warnings = [], []
    if not env.get("SIGNUP_CODE") and not open_signup:
        problems.append("SIGNUP_CODE is not set: anyone with the link could sign up (set it in .env, or pass "
                        "--open-signup)")
    if not (env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN")):
        warnings.append("no ANTHROPIC_API_KEY: chat answers will be quotes and questions rule-made (offline mode); "
                        "run scripts/check_claude.py once a key is set")
    try:
        explore = float(env.get("COACH_EXPLORE") or 0)
    except ValueError:
        explore = -1.0
    if not 0 <= explore <= 1:
        problems.append(f"COACH_EXPLORE={env.get('COACH_EXPLORE')!r} must be a share between 0 and 1 (e.g. 0.2)")
    elif explore == 0:
        warnings.append("COACH_EXPLORE is 0: the coach always uses its rules, so the beta can't show which study "
                        "method works when (Phase 4c; 0.2 recommended)")
    db = env.get("DATABASE_URL", "")
    if not db or db.startswith("sqlite"):
        warnings.append("database = SQLite file (fine for 5-15 classmates): back it up daily "
                        "(copy stressbuddies.db while the server is stopped, or use PostgreSQL)")
    for f, what in (("models/forgetting_lgbm_portable.txt", "forgetting model"), ("models/bkt_params.json", "BKT"),
                    ("models/notes_retrieval.json", "notes search choice")):
        if not (ROOT / f).exists():
            warnings.append(f"{what} missing ({f}): the API falls back to defaults; see README step 3")
    if not (ROOT / "models" / "mood_text" / "head.pt").exists():
        warnings.append("mood text model missing (models/mood_text/): chat mood uses keyword rules")
    try:
        checked = date.fromisoformat(json.loads(CONTACTS.read_text(encoding="utf-8"))["last_checked"])
        age = (date.today() - checked).days
        if age > CONTACTS_MAX_AGE_DAYS:
            problems.append(f"helpline numbers were last checked {age} days ago ({CONTACTS.name}): call/visit "
                            "each source, then update last_checked")
    except (OSError, KeyError, ValueError) as exc:
        problems.append(f"can't read {CONTACTS}: {exc}")
    if shutil.which("node") is None:
        problems.append("Node.js is not installed (needed for the app)")
    if not (APP / "node_modules").exists():
        problems.append("app dependencies missing: run `cd app && npm install`")
    if tunnel and shutil.which("cloudflared") is None:
        problems.append("--tunnel needs cloudflared (winget install Cloudflare.cloudflared)")
    return problems, warnings


BUILD_INPUTS = ("next.config.ts", "package.json", "package-lock.json", "tsconfig.json")


def needs_build() -> bool:
    """The build is older than the app's sources OR its config (a changed next.config.ts must rebuild)."""
    build_id = APP / ".next" / "BUILD_ID"
    if not build_id.exists():
        return True
    files = [p for p in (APP / "src").rglob("*") if p.is_file()] + [APP / f for f in BUILD_INPUTS if (APP / f).exists()]
    return max((p.stat().st_mtime for p in files), default=0) > build_id.stat().st_mtime


def build_app() -> None:
    if not needs_build():
        return
    print("building the app (next build)...", flush=True)
    subprocess.run(["node", "node_modules/next/dist/bin/next", "build"], cwd=APP, check=True)


def wait_ready(url: str, procs, timeout_s: float = 180) -> bool:
    """True once the app answers and its /api proxy reaches the API (the models load for a few seconds)."""
    import urllib.request

    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if any(p.poll() is not None for _, p in procs):
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def pump(proc: subprocess.Popen, name: str, found: dict) -> None:
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m and "url" not in found:
            found["url"] = m[0]
            print(f"\n>>> share this with your classmates: {m[0]}  (plus the invite code)\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check the setup")
    ap.add_argument("--tunnel", action="store_true", help="public https:// address with cloudflared")
    ap.add_argument("--open-signup", action="store_true", help="allow sign-up without an invite code")
    ap.add_argument("--port", type=int, default=3000)
    args = ap.parse_args(argv)
    # the servers' logs contain characters like "▲": on Windows a redirected stdout is cp1252, and a print
    # that can't encode them killed the thread relaying the app's output (its pipe then fills and blocks)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    env = {**read_env_file(ROOT / ".env"), **os.environ, "AUTH_REQUIRED": "true"}
    problems, warnings = checks(env, args.open_signup, args.tunnel)
    for w in warnings:
        print("  ! " + w)
    for p in problems:
        print("  x " + p)
    if args.check or problems:
        print("ready to start" if not problems else f"{len(problems)} problem(s): fix them first")
        return 1 if problems else 0

    build_app()
    procs: list[tuple[str, subprocess.Popen]] = []
    found: dict = {}

    def start(name, cmd, cwd, extra_env=None):
        p = subprocess.Popen(cmd, cwd=cwd, env={**env, **(extra_env or {})}, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=pump, args=(p, name, found), daemon=True).start()
        procs.append((name, p))

    start("api", [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"], ROOT)
    start("app", ["node", "node_modules/next/dist/bin/next", "start", "-H", "0.0.0.0", "-p", str(args.port)], APP,
          {"API_URL": "http://127.0.0.1:8000"})
    if args.tunnel:
        start("tunnel", ["cloudflared", "tunnel", "--url", f"http://localhost:{args.port}"], ROOT)
    if not wait_ready(f"http://127.0.0.1:{args.port}/api/health", procs):
        print("the API or the app did not start: see the log above")
        for _, p in procs:
            p.terminate()
        return 1
    print(f"\nStress Buddies beta: http://localhost:{args.port}  ·  same Wi-Fi: http://{lan_ip()}:{args.port}"
          + ("  ·  public https address: printed by [tunnel] below" if args.tunnel else ""))
    print("Ctrl+C stops everything.\n", flush=True)
    try:
        while all(p.poll() is None for _, p in procs):
            time.sleep(1)
        dead = [n for n, p in procs if p.poll() is not None]
        print(f"stopped: {', '.join(dead)} exited")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    sys.exit(main())
