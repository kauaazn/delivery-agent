"""Where the API key comes from. The program never stores it: not in code, not in files, not on the command line."""
from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable
from typing import Any

from .config import Provider

ENV_VAR = "ANTHROPIC_API_KEY"
PROVIDER_ENV_VARS: dict[Provider, str] = {
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}
PROVIDER_LABELS: dict[Provider, str] = {
    "gemini": "Gemini",
    "claude": "Anthropic",
}
IS_WINDOWS = os.name == "nt"
MAX_TRIES = 3


def env_var_for(provider: Provider) -> str:
    return PROVIDER_ENV_VARS[provider]


def read_masked(prompt: str) -> str:
    """Read a secret from the terminal, showing one '*' per character: a paste is visible, the key is not.

    On Windows this reads the console key by key. Elsewhere it falls back to getpass, which shows nothing.
    """
    if not IS_WINDOWS:
        return getpass.getpass(prompt)
    import msvcrt

    msvcrt_mod: Any = msvcrt
    getwch: Callable[[], str] = msvcrt_mod.getwch

    sys.stdout.write(prompt)
    sys.stdout.flush()
    typed: list[str] = []
    while True:
        char = getwch()
        if char in ("\r", "\n"):
            break
        if char == "\x03":  # Ctrl+C
            raise KeyboardInterrupt
        if char in ("\x00", "\xe0"):  # arrow and function keys arrive as two codes: skip the second one
            getwch()
        elif char == "\b":  # backspace
            if typed:
                typed.pop()
                sys.stdout.write("\b \b")
        elif ord(char) >= 32:  # ignore any other control character
            typed.append(char)
            sys.stdout.write("*")
        sys.stdout.flush()
    sys.stdout.write("\n")
    return "".join(typed)


def problem_with(key: str, provider: Provider = "claude") -> str | None:
    """A mistake that is easy to spot without calling the API: the key pasted twice, or some other text."""
    if any(char.isspace() for char in key):
        return "The key has spaces in it."
    if provider == "gemini":
        if key.count("AIza") > 1:
            return "That looks like two keys pasted together."
        if not key.startswith("AIza"):
            return f"That is {len(key)} characters and does not start with AIza, so it is not a Gemini API key."
        if len(key) < 30:
            return f"That is only {len(key)} characters; a Gemini API key has about 39."
        return None
    if key.count("sk-ant-") > 1:
        return "That looks like two keys pasted together."
    if not key.startswith("sk-ant-"):
        return f"That is {len(key)} characters and does not start with sk-ant-, so it is not an Anthropic API key."
    if len(key) < 40:
        return f"That is only {len(key)} characters; a full key has about 100."
    return None


def resolve_api_key(
    provider: Provider = "claude",
    *,
    prompt: str | None = None,
    read_secret: Callable[[str], str] = read_masked,
    export_to_env: bool = False,
) -> str | None:
    """Obtain an API key from the environment or a masked interactive prompt.

    Returns the key string (kept in memory only) or None if unavailable.
    """
    env_var = env_var_for(provider)
    existing = (os.environ.get(env_var) or "").strip()
    if existing:
        return existing
    if not sys.stdin.isatty():
        return None
    label = PROVIDER_LABELS[provider]
    actual_prompt = (
        prompt
        or f"Paste your {label} API key once and press Enter (you will only see asterisks): "
    )
    for _ in range(MAX_TRIES):
        key = read_secret(actual_prompt).strip().strip("\"'").strip()
        if not key:
            return None
        problem = problem_with(key, provider=provider)
        if problem is None:
            if export_to_env:
                os.environ[env_var] = key
            return key
        print(f"{problem} Paste it just once and press Enter.")
    return None


def ensure_api_key(
    prompt: str | None = None,
    read_secret: Callable[[str], str] = read_masked,
    *,
    provider: Provider = "claude",
) -> bool:
    """Backward-compatible helper that checks/prompts for the provider's API key."""
    return (
        resolve_api_key(
            provider=provider,
            prompt=prompt,
            read_secret=read_secret,
            export_to_env=True,
        )
        is not None
    )
