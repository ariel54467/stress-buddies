"""Claude for chat answers, quiz questions and short-answer grading (Anthropic Python SDK).

Used only when Claude credentials are configured (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an
`ant auth login` profile). Without them, or when a call fails, every feature falls back to an offline
version: quoted lines from the notes instead of a written answer, rule-made questions instead of Claude's.

Model: claude-opus-5-5 by default (STRESSBUDDIES_LLM_MODEL to change it). Requests opt in to server-side
refusal fallbacks (`fallbacks="default"`), so a request a safety classifier declines is re-run on the
fallback model Anthropic recommends instead of failing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
PROMPTS = Path(__file__).with_name("prompts")


@dataclass(frozen=True)
class LLMConfig:
    mode: str = "auto"  # auto: Claude if credentials are configured | claude | offline
    model: str = DEFAULT_MODEL
    chat_effort: str = "low"  # grounded Q&A over a few slides; latency matters in a chat
    quiz_effort: str = "high"  # runs once per lecture; wrong answer keys are costly
    timeout_s: float = 120.0


class LLMUnavailable(RuntimeError):
    """Claude could not be used for this request (no credentials, API error, refusal, cut-off output)."""


class LLMRefused(LLMUnavailable):
    """Claude (and the server-side fallback model) declined the request."""


def credentials_configured() -> bool:
    env = os.environ
    if env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_PROFILE"):
        return True
    if env.get("ANTHROPIC_FEDERATION_RULE_ID") and env.get("ANTHROPIC_ORGANIZATION_ID"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()  # `ant auth login` profile


def make_client(cfg: LLMConfig):
    """An Anthropic client, or None for offline mode."""
    if cfg.mode == "offline" or (cfg.mode == "auto" and not credentials_configured()):
        return None
    import anthropic

    return anthropic.Anthropic(timeout=cfg.timeout_s, max_retries=2)


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


def _fallback_kwargs(model: str) -> dict:
    """Server-side refusal fallbacks exist for the Opus 5.x / Sonnet 5.5 / Fable / Mythos models."""
    if model.startswith(("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5", "claude-mythos-5")):
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    return {}


def _call(fn, **kwargs):
    import anthropic

    try:
        return fn(**kwargs)
    except anthropic.AuthenticationError as exc:
        raise LLMUnavailable(f"Claude credentials were rejected ({exc.status_code})") from exc
    except anthropic.PermissionDeniedError as exc:
        raise LLMUnavailable(f"this API key may not use {kwargs.get('model')} ({exc.status_code})") from exc
    except anthropic.NotFoundError as exc:
        raise LLMUnavailable(f"model {kwargs.get('model')!r} not found") from exc
    except anthropic.RateLimitError as exc:
        raise LLMUnavailable("Claude rate limit reached (retried twice)") from exc
    except anthropic.BadRequestError as exc:
        raise LLMUnavailable(f"Claude rejected the request: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise LLMUnavailable(f"Claude API error {exc.status_code}") from exc
    except anthropic.APIConnectionError as exc:
        raise LLMUnavailable("could not reach the Claude API") from exc


def _check_stop(response) -> None:
    if response.stop_reason == "refusal":
        raise LLMRefused("Claude declined this request")
    if response.stop_reason == "max_tokens":
        raise LLMUnavailable("Claude's answer was cut off (max_tokens)")


def create(client, cfg: LLMConfig, *, effort: str, **kwargs):
    """messages.create with effort + refusal fallbacks. Returns the BetaMessage."""
    response = _call(client.beta.messages.create, model=cfg.model, output_config={"effort": effort},
                     **_fallback_kwargs(cfg.model), **kwargs)
    _check_stop(response)
    return response


def parse(client, cfg: LLMConfig, *, effort: str, output_format, **kwargs):
    """Structured output: the reply is validated against the pydantic model `output_format`."""
    import pydantic

    try:
        response = _call(client.beta.messages.parse, model=cfg.model, output_config={"effort": effort},
                         output_format=output_format, **_fallback_kwargs(cfg.model), **kwargs)
    except pydantic.ValidationError as exc:
        raise LLMUnavailable("Claude's structured reply did not match the schema") from exc
    _check_stop(response)
    if response.parsed_output is None:
        raise LLMUnavailable("Claude returned no structured output")
    return response.parsed_output
