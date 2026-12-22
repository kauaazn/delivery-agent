"""The agent loop, driven by scripted fakes for Claude and Gemini (no API key, no network)."""
from __future__ import annotations

import json

import pytest

from delivery_agent.agent import MAX_TOKENS_MESSAGE, Agent
from delivery_agent.tools import TOOLS
from fakes import (
    FakeClaude,
    FakeGemini,
    gemini_refusal,
    gemini_text,
    gemini_tool_call,
    gemini_tool_calls,
    max_tokens,
    refusal,
    text,
    tool_call,
    tool_calls,
)

ORDER = {"items": [{"item_id": 1, "quantity": 2}], "zone": "centro", "customer_name": "Ana"}


def make_agent(fake, shop, confirm=lambda name, summary: True, **kwargs):
    return Agent(
        fake,
        shop,
        model=kwargs.pop("model", "test-model"),
        system="You are a test assistant.",
        confirm=confirm,
        **kwargs,
    )


def tool_results(request):
    """The tool_result blocks in the last message sent to Claude, keyed by tool_use_id."""
    last = request["messages"][-1]
    assert last["role"] == "user"
    return {block["tool_use_id"]: block for block in last["content"] if block["type"] == "tool_result"}


# --- the basics -------------------------------------------------------------------------------


def test_answers_without_tools(shop):
    fake = FakeClaude(text("Olá!"))
    assert make_agent(fake, shop).chat("oi") == "Olá!"
    assert len(fake.requests) == 1


def test_the_request_has_the_expected_shape(shop):
    fake = FakeClaude(text("Olá!"))
    make_agent(fake, shop).chat("oi")
    (request,) = fake.requests
    assert request["model"] == "test-model"
    assert request["system"] == "You are a test assistant."
    assert request["tools"] == TOOLS
    assert request["max_tokens"] >= 1024
    assert request["messages"][0] == {"role": "user", "content": "oi"}
    assert "temperature" not in request  # Claude Opus 5.5 rejects sampling parameters


def test_runs_the_requested_tool_and_sends_the_result_back(shop):
    fake = FakeClaude(tool_call("search_menu", {"query": "margherita"}, "toolu_a"), text("Temos a Margherita."))
    assert make_agent(fake, shop).chat("tem margherita?") == "Temos a Margherita."
    assert len(fake.requests) == 2
    results = tool_results(fake.requests[1])
    assert set(results) == {"toolu_a"}
    assert "Pizza Margherita" in results["toolu_a"]["content"]


def test_parallel_tool_calls_are_answered_in_one_user_message(shop):
    fake = FakeClaude(
        tool_calls(("search_menu", {"query": "pizza"}, "toolu_1"), ("search_menu", {"query": "temaki"}, "toolu_2")),
        text("ok"),
    )
    make_agent(fake, shop).chat("mostre pizzas e temakis")
    assert set(tool_results(fake.requests[1])) == {"toolu_1", "toolu_2"}


def test_the_assistant_turn_is_echoed_back_unchanged(shop):
    first = tool_call("search_menu", {"query": "pizza"}, "toolu_a")
    fake = FakeClaude(first, text("ok"))
    make_agent(fake, shop).chat("x")
    assert fake.requests[1]["messages"][1] == {"role": "assistant", "content": first.content}


def test_history_is_kept_between_turns(shop):
    fake = FakeClaude(text("a"), text("b"))
    agent = make_agent(fake, shop)
    agent.chat("um")
    agent.chat("dois")
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["user", "assistant", "user"]


# --- guardrails -------------------------------------------------------------------------------


def test_creating_an_order_shows_authoritative_summary_and_respects_no(shop):
    asked = []

    def confirm(name, summary):
        asked.append((name, summary))
        return False

    fake = FakeClaude(tool_call("create_order", ORDER, "toolu_w"), text("Tudo bem, não pedi."))
    answer = make_agent(fake, shop, confirm).chat("pode pedir")
    assert len(asked) == 1
    tool_name, summary = asked[0]
    assert tool_name == "create_order"
    assert summary["restaurant"] == "Forno Doce"
    assert summary["lines"][0]["name"] == "Pizza Margherita"
    assert summary["total_brl"] == "R$ 89,00"
    assert shop.order_count == 0
    assert tool_results(fake.requests[1])["toolu_w"]["is_error"] is True
    assert answer == "Tudo bem, não pedi."


def test_invalid_write_tool_is_rejected_before_asking_human(shop, clock):
    def confirm(_name, _summary):
        raise AssertionError("invalid write calls must never prompt the human")

    # Mixed restaurants in create_order
    bad_order = {
        "items": [{"item_id": 1, "quantity": 1}, {"item_id": 8, "quantity": 1}],
        "zone": "centro",
        "customer_name": "Ana",
    }
    fake = FakeClaude(tool_call("create_order", bad_order, "toolu_bad"), text("Só um restaurante."))
    make_agent(fake, shop, confirm).chat("mistura tudo")
    assert tool_results(fake.requests[1])["toolu_bad"]["is_error"] is True

    # Late cancel_order
    order_id = shop.place_order([(1, 1)], "centro", "Ana")["order_id"]
    clock.advance(20)
    fake2 = FakeClaude(tool_call("cancel_order", {"order_id": order_id}, "toolu_late"), text("Já saiu."))
    make_agent(fake2, shop, confirm).chat("cancela")
    assert tool_results(fake2.requests[1])["toolu_late"]["is_error"] is True


def test_a_confirmed_order_goes_through(shop):
    fake = FakeClaude(tool_call("create_order", ORDER, "toolu_w"), text("Pedido feito."))
    make_agent(fake, shop, confirm=lambda name, summary: True).chat("pode pedir")
    assert shop.order_count == 1
    result = tool_results(fake.requests[1])["toolu_w"]
    assert not result.get("is_error")
    assert json.loads(result["content"])["order_id"] == "ORD-1001"


def test_read_only_tools_never_ask_for_confirmation(shop):
    def confirm(name, summary):
        raise AssertionError("read-only tools must not ask the customer")

    fake = FakeClaude(
        tool_calls(
            ("search_menu", {"query": "pizza"}, "toolu_1"),
            ("quote_order", {"items": ORDER["items"], "zone": "centro"}, "toolu_2"),
        ),
        text("ok"),
    )
    make_agent(fake, shop, confirm).chat("x")


def test_tool_errors_go_back_to_the_model_instead_of_crashing(shop):
    bad_item = {"items": [{"item_id": 999, "quantity": 1}], "zone": "centro"}
    fake = FakeClaude(tool_call("quote_order", bad_item, "toolu_q"), text("Esse item não existe."))
    answer = make_agent(fake, shop).chat("quero o item 999")
    result = tool_results(fake.requests[1])["toolu_q"]
    assert result["is_error"] is True and "unknown item" in result["content"]
    assert answer == "Esse item não existe."


def test_an_unknown_tool_is_reported_as_an_error(shop):
    fake = FakeClaude(tool_call("refund_everyone", {}, "toolu_x"), text("Não posso fazer isso."))
    answer = make_agent(fake, shop).chat("devolva tudo")
    assert tool_results(fake.requests[1])["toolu_x"]["is_error"] is True
    assert answer == "Não posso fazer isso."


def test_it_stops_after_max_steps_and_rolls_back_orphaned_turn(shop):
    fake = FakeClaude(*[tool_call("search_menu", {"query": "pizza"}, f"toolu_{i}") for i in range(10)])
    agent = make_agent(fake, shop, max_steps=3)
    answer = agent.chat("x")
    assert len(fake.requests) == 3
    assert isinstance(answer, str) and answer.strip()
    assert agent.messages == []  # rolled back cleanly, no dangling tool_result


def test_last_step_does_not_execute_orphaned_write_tool(shop):
    fake = FakeClaude(tool_call("create_order", ORDER, "toolu_w"))
    agent = make_agent(fake, shop, max_steps=1)
    agent.chat("crie")
    assert shop.order_count == 0
    assert agent.messages == []


def test_a_refusal_is_handled_gracefully_and_rolls_back_history(shop):
    fake = FakeClaude(refusal(), text("ok"))
    agent = make_agent(fake, shop)
    answer = agent.chat("x")
    assert isinstance(answer, str) and answer.strip()
    assert agent.messages == []  # refused user message was also removed
    agent.chat("y")
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["user"]
    assert fake.requests[1]["messages"][0]["content"] == "y"


def test_api_error_rolls_back_history_so_next_turn_is_clean(shop):
    fake = FakeClaude(RuntimeError("network down"), text("oi de novo"))
    agent = make_agent(fake, shop)
    with pytest.raises(RuntimeError, match="network down"):
        agent.chat("primeira")
    assert agent.messages == []
    assert agent.chat("segunda") == "oi de novo"
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["user"]


def test_max_tokens_with_truncated_tool_use_rolls_back(shop):
    fake = FakeClaude(max_tokens(with_tool=True))
    agent = make_agent(fake, shop)
    assert agent.chat("x") == MAX_TOKENS_MESSAGE
    assert agent.messages == []


# --- Gemini provider loop ---------------------------------------------------------------------


def test_agent_runs_full_gemini_tool_loop_and_preserves_thought_signature(shop):
    sig = b"opaque-thought-sig"
    fake = FakeGemini(
        gemini_tool_call("search_menu", {"query": "margherita"}, thought_signature=sig),
        gemini_tool_call("create_order", ORDER),
        gemini_text("Pedido ORD-1001 confirmado!"),
    )
    asked = []
    agent = make_agent(
        fake,
        shop,
        model="gemini-2.5-flash",
        confirm=lambda name, summary: (asked.append((name, summary["total_brl"])), True)[1],
    )
    answer = agent.chat("2 pizzas margherita pro centro, Ana")
    assert answer == "Pedido ORD-1001 confirmado!"
    assert asked == [("create_order", "R$ 89,00")]
    assert shop.order_count == 1
    assert len(fake.requests) == 3
    # Verify thought_signature from turn 1 was echoed back intact on turn 2
    model_turn = fake.requests[1]["contents"][1]
    assert model_turn.parts[0].thought_signature == sig


def test_gemini_parallel_tool_calls_and_safety_refusal(shop):
    fake = FakeGemini(
        gemini_tool_calls(("search_menu", {"query": "pizza"}), ("search_menu", {"query": "temaki"})),
        gemini_text("Temos ambos!"),
        gemini_refusal(),
    )
    agent = make_agent(fake, shop, model="gemini-2.5-flash")
    assert agent.chat("pizzas e temakis") == "Temos ambos!"
    # Tool results sent together in one user Content
    tool_resp_turn = fake.requests[1]["contents"][2]
    assert len(tool_resp_turn.parts) == 2
    # Safety refusal does not corrupt earlier clean history
    history_before = len(agent.messages)
    agent.chat("pedido proibido")
    assert len(agent.messages) == history_before
