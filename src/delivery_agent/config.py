"""Runtime settings, read from environment variables. Keys are never hardcoded."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

Provider = Literal["gemini", "claude"]

DEFAULT_PROVIDER: Provider = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_MODEL = DEFAULT_GEMINI_MODEL

DEFAULT_MODELS: dict[Provider, str] = {
    "gemini": DEFAULT_GEMINI_MODEL,
    "claude": DEFAULT_CLAUDE_MODEL,
}
_VALID_PROVIDERS: set[str] = set(DEFAULT_MODELS)


def infer_provider(model: str) -> Provider:
    """Infer LLM provider from a model identifier (defaults to Claude for non-Gemini names)."""
    if model.strip().lower().startswith("gemini"):
        return "gemini"
    return "claude"


def _parse_max_steps(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        steps = int(raw.strip())
    except ValueError as exc:
        raise ValueError("AGENT_MAX_STEPS must be a positive integer.") from exc
    if steps < 1:
        raise ValueError("AGENT_MAX_STEPS must be at least 1.")
    return steps


@dataclass(frozen=True)
class Settings:
    provider: Provider = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    max_steps: int = 8
    enable_fallbacks: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        raw_provider = (os.environ.get("AGENT_PROVIDER") or "").strip().lower()
        raw_model = (os.environ.get("AGENT_MODEL") or "").strip()

        if raw_provider:
            if raw_provider not in _VALID_PROVIDERS:
                raise ValueError(
                    f"AGENT_PROVIDER must be one of {sorted(_VALID_PROVIDERS)}, got {raw_provider!r}."
                )
            provider: Provider = raw_provider  # type: ignore[assignment]
        elif raw_model:
            provider = infer_provider(raw_model)
        else:
            provider = DEFAULT_PROVIDER

        model = raw_model or DEFAULT_MODELS[provider]
        max_steps = _parse_max_steps(os.environ.get("AGENT_MAX_STEPS"), cls.max_steps)

        raw_fallbacks = os.environ.get("ENABLE_FALLBACKS")
        if raw_fallbacks is None or not raw_fallbacks.strip():
            enable_fallbacks = provider == "claude"
        else:
            enable_fallbacks = raw_fallbacks.strip().lower() not in {"0", "false", "no"}

        return cls(
            provider=provider,
            model=model,
            max_steps=max_steps,
            enable_fallbacks=enable_fallbacks,
        )
