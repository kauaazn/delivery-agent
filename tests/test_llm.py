"""llm.py is the only place that builds Claude and Gemini requests, so the rules live here."""
from __future__ import annotations

from delivery_agent.llm import (
    FALLBACK_BETA,
    _strip_additional_properties,
    call_claude,
    call_gemini,
)
from delivery_agent.tools import TOOLS
from fakes import FakeClaude, FakeGemini, gemini_refusal, gemini_text, gemini_tool_call, text

MESSAGES = [{"role": "user", "content": "oi"}]


def ask(fake, **kwargs):
    return call_claude(
        fake,
        model=kwargs.pop("model", "claude-opus-5-5"),
        system="s",
        tools=[],
        messages=MESSAGES,
        **kwargs,
    )


# --- Claude -----------------------------------------------------------------------------------


def test_the_default_request_uses_the_stable_endpoint():
    fake = FakeClaude(text("ok"))
    ask(fake)
    (request,) = fake.requests
    assert request["_endpoint"] == "stable"
    assert request["max_tokens"] >= 1024


def test_the_request_has_no_parameters_that_opus_5_5_rejects():
    fake = FakeClaude(text("ok"))
    ask(fake)
    (request,) = fake.requests
    for rejected in ("temperature", "top_p", "top_k", "tool_choice", "thinking"):
        assert rejected not in request


def test_the_effort_is_set_explicitly():
    fake = FakeClaude(text("ok"))
    ask(fake)
    assert fake.requests[0]["output_config"] == {"effort": "medium"}


def test_fallbacks_use_the_beta_endpoint_with_the_default_fallback():
    fake = FakeClaude(text("ok"))
    ask(fake, fallbacks=True)
    (request,) = fake.requests
    assert request["_endpoint"] == "beta"
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"


def test_haiku_never_gets_fallbacks():
    fake = FakeClaude(text("ok"))
    ask(fake, model="CLAUDE-HAIKU-5-5", fallbacks=True)
    (request,) = fake.requests
    assert request["_endpoint"] == "stable" and "fallbacks" not in request


# --- Gemini -----------------------------------------------------------------------------------


def test_strip_additional_properties_recursively_removes_key():
    cleaned = _strip_additional_properties(TOOLS[1]["input_schema"])
    assert "additionalProperties" not in cleaned
    assert "additionalProperties" not in cleaned["properties"]["items"]["items"]


def test_call_gemini_builds_tools_and_normalizes_text_response():
    fake = FakeGemini(gemini_text("Olá do Gemini!"))
    resp = call_gemini(
        fake,
        model="gemini-2.5-flash",
        system="sys",
        tools=TOOLS,
        messages=MESSAGES,
    )
    assert resp.stop_reason == "end_turn"
    assert resp.content[0].text == "Olá do Gemini!"
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (90, 15)
    req = fake.requests[0]
    assert req["model"] == "gemini-2.5-flash"
    assert req["config"].system_instruction == "sys"
    assert len(req["config"].tools[0].function_declarations) == len(TOOLS)


def test_call_gemini_normalizes_function_call_and_safety_refusal():
    fake = FakeGemini(gemini_tool_call("search_menu", {"query": "pizza"}), gemini_refusal())
    r1 = call_gemini(fake, model="gemini-2.5-flash", system="sys", tools=TOOLS, messages=MESSAGES)
    assert r1.stop_reason == "tool_use"
    assert r1.content[0].type == "tool_use" and r1.content[0].name == "search_menu"

    r2 = call_gemini(fake, model="gemini-2.5-flash", system="sys", tools=TOOLS, messages=MESSAGES)
    assert r2.stop_reason == "refusal"
