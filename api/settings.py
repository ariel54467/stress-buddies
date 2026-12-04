"""API configuration from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from stressbuddies.paths import MODELS, ROOT


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # postgresql+psycopg://user:pass@host:5432/db for Postgres; SQLite file by default for local dev
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{(ROOT / 'stressbuddies.db').as_posix()}"))
    models_dir: Path = field(default_factory=lambda: Path(_env("STRESSBUDDIES_MODELS_DIR", str(MODELS))))
    recall_threshold: float = field(default_factory=lambda: float(_env("RECALL_THRESHOLD", "0.9")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(o for o in _env("CORS_ORIGINS", "http://localhost:3000").split(",") if o))
    # where the chat-mood transformer runs: "cpu" (default, ~20-50 ms a message) or "cuda"
    mood_text_device: str = field(default_factory=lambda: _env("MOOD_TEXT_DEVICE", "cpu"))
    # best text-mood model to use: auto (transformer > tfidf > keyword rules), tfidf or lexicon
    mood_text_model: str = field(default_factory=lambda: _env("MOOD_TEXT_MODEL", "auto"))
    # Phase 2: search over lecture notes. Embedder: '' = the one chosen by scripts/eval_retrieval.py
    # (models/notes_retrieval.json); 'hashing' needs no model download (keyword-only, for tests)
    notes_embedder: str = field(default_factory=lambda: _env("NOTES_EMBEDDER", ""))
    # auto = GPU if there is one (uploads ~0.02 s/page instead of ~0.3 s/page on CPU), else CPU
    notes_device: str = field(default_factory=lambda: _env("NOTES_DEVICE", "auto"))
    max_upload_mb: float = field(default_factory=lambda: float(_env("MAX_UPLOAD_MB", "30")))
    # Claude for chat answers + quiz questions: auto = use it when credentials are configured
    # (ANTHROPIC_API_KEY or `ant auth login`), claude = always, offline = never
    llm_mode: str = field(default_factory=lambda: _env("STRESSBUDDIES_LLM", "auto"))
    llm_model: str = field(default_factory=lambda: _env("STRESSBUDDIES_LLM_MODEL", "claude-opus-5-5"))
    llm_chat_effort: str = field(default_factory=lambda: _env("STRESSBUDDIES_CHAT_EFFORT", "low"))
    llm_quiz_effort: str = field(default_factory=lambda: _env("STRESSBUDDIES_QUIZ_EFFORT", "high"))
    # Phase 3 (M10): accounts. true = every request needs a sign-in token (set it for the class beta);
    # false = local dev / tests, where a token is checked if sent but not required
    auth_required: bool = field(default_factory=lambda: _env("AUTH_REQUIRED", "false").lower() in ("1", "true", "yes"))
    # invite code for sign-up (empty = anyone who can reach the server can sign up)
    signup_code: str = field(default_factory=lambda: _env("SIGNUP_CODE", ""))
    token_days: float = field(default_factory=lambda: float(_env("TOKEN_DAYS", "30")))
    # Phase 4c, the bandit coach. Share of study suggestions that try a random method instead of the usual one
    # (0 = never; 0.2 for the beta, so the logs can say which method works when). Always logged with its odds.
    coach_explore: float = field(default_factory=lambda: float(_env("COACH_EXPLORE", "0") or 0))  # "" = 0
    # auto = the learned policy if scripts/coach_bandit.py --serve saved one (models/coach_bandit.json);
    # rules = always the 12 rules
    coach_policy: str = field(default_factory=lambda: _env("COACH_POLICY", "auto"))
