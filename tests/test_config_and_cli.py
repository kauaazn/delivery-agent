"""Tests for Settings.from_env() and CLI helpers."""
from __future__ import annotations

import pytest

from delivery_agent.cli import ask_confirmation
from delivery_agent.config import DEFAULT_CLAUDE_MODEL, DEFAULT_GEMINI_MODEL, Settings


def test_settings_defaults_to_gemini(monkeypatch):
    for var in ("AGENT_PROVIDER", "AGENT_MODEL", "AGENT_MAX_STEPS", "ENABLE_FALLBACKS"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.provider == "gemini"
    assert s.model == DEFAULT_GEMINI_MODEL
    assert s.max_steps == 8
    assert s.enable_fallbacks is False


def test_settings_infers_claude_from_model_name(monkeypatch):
    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.setenv("AGENT_MODEL", "claude-haiku-5-5")
    monkeypatch.delenv("ENABLE_FALLBACKS", raising=False)
    s = Settings.from_env()
    assert s.provider == "claude"
    assert s.model == "claude-haiku-5-5"
    assert s.enable_fallbacks is True


def test_settings_treats_blank_model_as_default(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "claude")
    monkeypatch.setenv("AGENT_MODEL", "   ")
    s = Settings.from_env()
    assert s.provider == "claude"
    assert s.model == DEFAULT_CLAUDE_MODEL


@pytest.mark.parametrize("bad_steps", ["0", "-2", "abc"])
def test_settings_rejects_invalid_max_steps(monkeypatch, bad_steps):
    monkeypatch.setenv("AGENT_MAX_STEPS", bad_steps)
    with pytest.raises(ValueError, match="AGENT_MAX_STEPS"):
        Settings.from_env()


def test_settings_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "openai")
    with pytest.raises(ValueError, match="AGENT_PROVIDER"):
        Settings.from_env()


def test_ask_confirmation_prints_human_summary_and_handles_interrupt(monkeypatch, capsys):
    summary = {
        "restaurant": "Forno Doce",
        "customer_name": "Ana",
        "zone": "centro",
        "lines": [{"name": "Pizza Margherita", "quantity": 2, "line_brl": "R$ 84,00"}],
        "subtotal_brl": "R$ 84,00",
        "delivery_fee_brl": "R$ 5,00",
        "discount_brl": "R$ 0,00",
        "total_brl": "R$ 89,00",
        "coupon": None,
        "eta_minutes": 30,
    }
    monkeypatch.setattr("builtins.input", lambda _prompt: "sim")
    assert ask_confirmation("create_order", summary) is True
    out = capsys.readouterr().out
    assert "Pizza Margherita" in out and "R$ 89,00" in out

    def raise_interrupt(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_interrupt)
    assert ask_confirmation("create_order", summary) is False
