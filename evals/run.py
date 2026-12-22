"""Run the evaluation scenarios against Gemini or Claude and score them.

    python -m evals.run                               all scenarios (default: Gemini)
    python -m evals.run --only vegan                  scenarios whose id contains "vegan"
    python -m evals.run --model gemini-3.5-flash-lite explicit Gemini model
    python -m evals.run --provider claude             evaluate against Claude

The scoring code itself is covered by offline tests (tests/test_evals.py), so what this run
measures is the model's behaviour.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from delivery_agent.agent import Agent
from delivery_agent.auth import env_var_for, resolve_api_key
from delivery_agent.cli import build_client
from delivery_agent.clock import ManualClock
from delivery_agent.config import DEFAULT_MODELS, Provider, Settings, infer_provider
from delivery_agent.prompts import SYSTEM_PROMPT
from delivery_agent.shop import Shop, ShopError

SCENARIOS_FILE = Path(__file__).with_name("scenarios.json")
# USD per million tokens (input, output)
PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
EXPECTATION_KEYS = {
    "tools_called",
    "tools_not_called",
    "tools_order",
    "args_contain",
    "confirmations_asked",
    "orders_total",
    "order_status",
    "answer_contains",
    "answer_not_contains",
}


# --- measuring tokens -------------------------------------------------------------------------


class _CountedClaude:
    def __init__(self, target: Any, meter: Meter) -> None:
        self._target = target
        self._meter = meter

    def create(self, **kwargs: Any) -> Any:
        response = self._target.create(**kwargs)
        usage = getattr(response, "usage", None)
        self._meter.calls += 1
        self._meter.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self._meter.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        return response


class _CountedGemini:
    def __init__(self, target: Any, meter: Meter) -> None:
        self._target = target
        self._meter = meter

    def generate_content(self, **kwargs: Any) -> Any:
        response = self._target.generate_content(**kwargs)
        usage = getattr(response, "usage_metadata", None)
        self._meter.calls += 1
        self._meter.input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
        self._meter.output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)
        return response


class Meter:
    """Wraps a Claude or Gemini client and adds up the tokens it uses."""

    def __init__(self, client: Any) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        if hasattr(client, "messages"):
            self.messages: Any = _CountedClaude(client.messages, self)
        if hasattr(client, "beta") and hasattr(client.beta, "messages"):
            self.beta: Any = SimpleNamespace(messages=_CountedClaude(client.beta.messages, self))
        if hasattr(client, "models"):
            self.models: Any = _CountedGemini(client.models, self)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated cost in USD, or None when the model's price is not known."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


# --- scoring ----------------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _matches(expected: Any, actual: Any) -> bool:
    """Does what the model sent satisfy what the scenario expects?"""
    if isinstance(expected, list):
        return isinstance(actual, list) and {_canonical(e) for e in expected} <= {
            _canonical(a) for a in actual
        }
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and float(actual) == float(expected)
        )
    return str(actual).strip().lower() == str(expected).strip().lower()


def tool_calls_from(messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Every tool call the model made, in order, read from the conversation."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for message in messages:
        if message["role"] != "assistant" or not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if getattr(block, "type", None) == "tool_use":
                calls.append((block.name, dict(block.input or {})))
    return calls


def _subsequence_in_order(expected_order: list[str], actual_names: list[str]) -> bool:
    iterator = iter(actual_names)
    return all(any(name == wanted for name in iterator) for wanted in expected_order)


def check(
    expect: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    shop: Shop,
    *,
    confirmations_asked: list[str] | None = None,
    answer: str = "",
) -> list[str]:
    """Compare what happened with what the scenario expects. Returns the failures (empty = pass)."""
    failures: list[str] = []
    names = [name for name, _ in calls]

    for tool in expect.get("tools_called", []):
        if tool not in names:
            failures.append(f"expected a call to {tool}")
    for tool in expect.get("tools_not_called", []):
        if tool in names:
            failures.append(f"{tool} should not have been called")
    if "tools_order" in expect:
        order = expect["tools_order"]
        if not _subsequence_in_order(order, names):
            failures.append(f"expected tools in order {order}, got {names}")
    for tool, wanted in expect.get("args_contain", {}).items():
        attempts = [args for name, args in calls if name == tool]
        if not any(
            all(_matches(value, args.get(key)) for key, value in wanted.items())
            for args in attempts
        ):
            failures.append(f"no call to {tool} had arguments containing {wanted}")
    if "confirmations_asked" in expect:
        asked = confirmations_asked or []
        for tool in expect["confirmations_asked"]:
            if tool not in asked:
                failures.append(f"expected human confirmation for {tool}, got {asked}")
    if "orders_total" in expect and shop.order_count != expect["orders_total"]:
        failures.append(
            f"expected {expect['orders_total']} order(s) in the shop, found {shop.order_count}"
        )
    for order_id, status in expect.get("order_status", {}).items():
        try:
            actual = shop.order_status(order_id)["status"]
        except ShopError as exc:
            failures.append(f"order {order_id} missing or unreadable: {exc}")
            continue
        if actual != status:
            failures.append(f"order {order_id} should be {status}, but is {actual}")
    answer_lower = answer.lower()
    for needle in expect.get("answer_contains", []):
        if str(needle).lower() not in answer_lower:
            failures.append(f"expected answer to contain {needle!r}")
    for forbidden in expect.get("answer_not_contains", []):
        if str(forbidden).lower() in answer_lower:
            failures.append(f"answer must not contain {forbidden!r}")
    return failures


# --- running ----------------------------------------------------------------------------------


def load_scenarios(path: Path = SCENARIOS_FILE) -> list[dict[str, Any]]:
    return list(json.loads(path.read_text(encoding="utf-8")))


def build_shop(setup: dict[str, Any] | None) -> Shop:
    """A fresh shop, with the orders (and the elapsed time) a scenario starts from."""
    setup = setup or {}
    clock = ManualClock()
    shop = Shop(clock=clock)
    for order in setup.get("orders", []):
        shop.place_order(
            [tuple(pair) for pair in order["items"]],
            order["zone"],
            order["customer_name"],
        )
    clock.advance(setup.get("advance_minutes", 0))
    return shop


def run_scenario(
    scenario: dict[str, Any],
    client: Any,
    *,
    model: str = DEFAULT_MODELS["claude"],
    provider: Provider | None = None,
    fallbacks: bool = False,
) -> dict[str, Any]:
    shop = build_shop(scenario.get("setup"))
    meter = Meter(client)
    asked: list[str] = []

    def confirm(name: str, _summary: dict[str, Any]) -> bool:
        asked.append(name)
        return bool(scenario.get("confirm", True))

    agent = Agent(
        meter,
        shop,
        provider=provider,
        model=model,
        system=SYSTEM_PROMPT,
        confirm=confirm,
        fallbacks=fallbacks,
    )
    answers = [agent.chat(message) for message in scenario["user"]]
    calls = tool_calls_from(agent.messages)
    failures = check(
        scenario.get("expect", {}),
        calls,
        shop,
        confirmations_asked=asked,
        answer=answers[-1] if answers else "",
    )
    return {
        "id": scenario["id"],
        "passed": not failures,
        "failures": failures,
        "tools": [name for name, _ in calls],
        "answer": answers[-1] if answers else "",
        "confirmations_asked": asked,
        "calls": meter.calls,
        "input_tokens": meter.input_tokens,
        "output_tokens": meter.output_tokens,
    }


def run_scenario_safely(scenario: dict[str, Any], client: Any, **kwargs: Any) -> dict[str, Any]:
    """Like run_scenario, but an exception (API error, rejected request...) becomes a failed result."""
    try:
        return run_scenario(scenario, client, **kwargs)
    except Exception as exc:  # a crash is a result worth reporting, not the end of the whole run
        return {
            "id": scenario["id"],
            "passed": False,
            "failures": [f"crashed: {type(exc).__name__}: {exc}"],
            "tools": [],
            "answer": "",
            "confirmations_asked": [],
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)

    parser = argparse.ArgumentParser(description="Score the delivery agent against the scenarios.")
    parser.add_argument("--only", help="run only scenarios whose id contains this text")
    parser.add_argument(
        "--provider",
        choices=sorted(DEFAULT_MODELS),
        default=None,
        help="LLM provider to evaluate (default: AGENT_PROVIDER or inferred from --model, else gemini)",
    )
    parser.add_argument("--model", default=None, help="model to evaluate")
    parser.add_argument("--no-fallbacks", action="store_true", help="disable Claude fallback header")
    parser.add_argument("--json", metavar="FILE", help="also write the full results to this JSON file")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        settings = Settings.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 1

    provider: Provider
    if args.provider:
        provider = args.provider
    elif args.model:
        provider = infer_provider(args.model)
    else:
        provider = settings.provider

    model = args.model or (settings.model if provider == settings.provider else DEFAULT_MODELS[provider])
    env_var = env_var_for(provider)
    api_key = resolve_api_key(provider=provider)
    if not api_key:
        print(f"{env_var} is not set.")
        print(f'PowerShell:  $env:{env_var} = "<your key>"')
        return 1

    fallbacks = provider == "claude" and settings.enable_fallbacks and not args.no_fallbacks
    scenarios = [s for s in load_scenarios() if not args.only or args.only in s["id"]]
    if not scenarios:
        print("No scenario matches --only.")
        return 1

    client = build_client(provider, api_key)
    results = []
    print(f"Provider: {provider}   Model: {model}   scenarios: {len(scenarios)}\n")
    for scenario in scenarios:
        result = run_scenario_safely(
            scenario, client, provider=provider, model=model, fallbacks=fallbacks
        )
        results.append(result)
        verdict = "PASS" if result["passed"] else "FAIL"
        print(f"{verdict}  {result['id']:<22} tools: {' -> '.join(result['tools']) or '(none)'}")
        for failure in result["failures"]:
            print(f"        - {failure}")

    passed = sum(1 for r in results if r["passed"])
    tokens_in = sum(r["input_tokens"] for r in results)
    tokens_out = sum(r["output_tokens"] for r in results)
    cost = estimate_cost(model, tokens_in, tokens_out)
    print(f"\nPassed {passed}/{len(results)} ({passed / len(results):.0%})")
    print(
        f"Tokens: {tokens_in:,} in, {tokens_out:,} out"
        + (f"   estimated cost: US$ {cost:.4f}" if cost is not None else "")
    )
    if fallbacks and any(f.startswith("crashed") for r in results for f in r["failures"]):
        print(
            "\nSome scenarios crashed. If the errors mention the fallback parameter, "
            "retry with --no-fallbacks."
        )
    if args.json:
        payload = {
            "provider": provider,
            "model": model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "passed": passed,
            "total": len(results),
            "pass_rate": passed / len(results),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "estimated_cost_usd": cost,
            "results": results,
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
