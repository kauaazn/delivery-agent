"""Where the API key comes from: the environment, or a masked prompt, and never anywhere else."""
from __future__ import annotations

import os
import sys

import pytest

from delivery_agent import auth

CLAUDE_KEY = "sk-ant-api03-" + "a" * 90  # shaped like a real Anthropic key, not a real one
GEMINI_KEY = "AIzaSy" + "B" * 33  # shaped like a real Gemini key (39 chars), not a real one


class FakeStdin:
    def __init__(self, interactive: bool) -> None:
        self._interactive = interactive

    def isatty(self) -> bool:
        return self._interactive


class FakeMsvcrt:
    """The Windows console, typing a scripted string one character at a time."""

    def __init__(self, typed: str) -> None:
        self._chars = iter(typed)

    def getwch(self) -> str:
        return next(self._chars)


def answering(*answers):
    """A stand-in for the prompt that gives each answer in turn."""
    remaining = iter(answers)
    return lambda prompt="": next(remaining)


def fail_if_asked(*_args, **_kwargs):
    raise AssertionError("the key must not be asked for here")


@pytest.fixture(autouse=True)
def no_keys_in_the_environment(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "AGENT_PROVIDER", "AGENT_MODEL"):
        monkeypatch.setenv(var, "placeholder")
        monkeypatch.delenv(var)


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setattr(sys, "stdin", FakeStdin(interactive=True))


def test_a_key_already_in_the_environment_is_used_without_asking(monkeypatch):
    monkeypatch.setenv(auth.ENV_VAR, CLAUDE_KEY)
    assert auth.ensure_api_key(read_secret=fail_if_asked) is True


def test_whitespace_only_env_var_is_not_treated_as_a_valid_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setattr(sys, "stdin", FakeStdin(interactive=False))
    assert auth.resolve_api_key("gemini", read_secret=fail_if_asked) is None


def test_nothing_is_asked_when_there_is_no_terminal(monkeypatch):
    monkeypatch.setattr(sys, "stdin", FakeStdin(interactive=False))
    assert auth.ensure_api_key(read_secret=fail_if_asked) is False
    assert auth.ENV_VAR not in os.environ


def test_in_a_terminal_the_key_is_asked_and_kept_only_in_this_process(terminal, capsys):
    assert auth.ensure_api_key(read_secret=answering(f"  {CLAUDE_KEY} \n")) is True
    assert os.environ[auth.ENV_VAR] == CLAUDE_KEY  # trimmed
    shown = capsys.readouterr()
    assert CLAUDE_KEY not in shown.out + shown.err  # never printed


def test_resolve_api_key_for_gemini_does_not_pollute_os_environ(terminal, capsys):
    key = auth.resolve_api_key("gemini", read_secret=answering(f"  {GEMINI_KEY} "))
    assert key == GEMINI_KEY
    assert "GEMINI_API_KEY" not in os.environ
    assert GEMINI_KEY not in capsys.readouterr().out


def test_gemini_key_validation_rejects_bad_prefix_and_double_paste(terminal, capsys):
    key = auth.resolve_api_key(
        "gemini",
        read_secret=answering("not-a-gemini-key", GEMINI_KEY + GEMINI_KEY, GEMINI_KEY),
    )
    assert key == GEMINI_KEY
    out = capsys.readouterr().out
    assert "AIza" in out and "two keys" in out


def test_quotes_around_the_pasted_key_are_dropped(terminal):
    assert auth.ensure_api_key(read_secret=answering(f'"{CLAUDE_KEY}"')) is True
    assert os.environ[auth.ENV_VAR] == CLAUDE_KEY


def test_an_empty_answer_means_there_is_no_key(terminal):
    assert auth.ensure_api_key(read_secret=answering("   ")) is False
    assert auth.ENV_VAR not in os.environ


def test_two_keys_pasted_together_are_rejected_and_asked_again(terminal, capsys):
    assert auth.ensure_api_key(read_secret=answering(CLAUDE_KEY + CLAUDE_KEY, CLAUDE_KEY)) is True
    assert os.environ[auth.ENV_VAR] == CLAUDE_KEY
    shown = capsys.readouterr().out
    assert "two keys" in shown and CLAUDE_KEY not in shown


def test_text_that_is_not_an_anthropic_key_is_rejected_with_its_length(terminal, capsys):
    assert auth.ensure_api_key(read_secret=answering("x" * 38, CLAUDE_KEY)) is True
    assert "38 characters" in capsys.readouterr().out


def test_a_key_that_was_cut_short_is_rejected_with_its_length(terminal, capsys):
    assert auth.ensure_api_key(read_secret=answering("sk-ant-api03-abc", CLAUDE_KEY)) is True
    assert "only 16 characters" in capsys.readouterr().out


def test_it_gives_up_after_three_bad_pastes(terminal):
    assert auth.ensure_api_key(read_secret=answering(*[CLAUDE_KEY + CLAUDE_KEY] * 3)) is False
    assert auth.ENV_VAR not in os.environ


def test_the_masked_prompt_shows_one_asterisk_per_character_and_never_the_key(monkeypatch, capsys):
    monkeypatch.setattr(auth, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", FakeMsvcrt("ab\bc\xe0H\x16d\r"))
    assert auth.read_masked("key: ") == "acd"
    shown = capsys.readouterr().out
    assert shown == "key: **\b \b**\n"
    assert "acd" not in shown


def test_the_evals_runner_says_how_to_set_a_key_when_there_is_none(monkeypatch, capsys):
    from evals.run import main

    monkeypatch.setattr(sys, "stdin", FakeStdin(interactive=False))
    assert main(["--only", "vegan"]) == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().out
    assert main(["--provider", "claude", "--only", "vegan"]) == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().out


def test_the_chat_says_how_to_set_a_key_when_there_is_none(monkeypatch, capsys):
    from delivery_agent.cli import main

    monkeypatch.setattr(sys, "stdin", FakeStdin(interactive=False))
    assert main([]) == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().out
