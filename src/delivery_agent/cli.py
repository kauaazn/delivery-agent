"""Terminal chat with the assistant:  python -m delivery_agent"""
from __future__ import annotations

import argparse
from typing import Any

from dotenv import load_dotenv

from .agent import Agent
from .auth import env_var_for, resolve_api_key
from .config import DEFAULT_MODELS, Provider, Settings, infer_provider
from .prompts import SYSTEM_PROMPT
from .shop import Shop
from .tools import format_confirmation_summary


def ask_confirmation(tool_name: str, summary: dict[str, Any]) -> bool:
    print(f"\n  [Confirmação necessária]\n  {format_confirmation_summary(tool_name, summary)}")
    try:
        answer = input("  Confirmar? [s/N] ")
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.strip().lower() in {"y", "yes", "s", "sim"}


def build_client(provider: Provider, api_key: str) -> Any:
    if provider == "gemini":
        from google import genai

        return genai.Client(api_key=api_key)
    import anthropic

    return anthropic.Anthropic(api_key=api_key)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)

    parser = argparse.ArgumentParser(description="Interactive delivery assistant CLI.")
    parser.add_argument(
        "--provider",
        choices=sorted(DEFAULT_MODELS),
        default=None,
        help="LLM provider (default: AGENT_PROVIDER or inferred from model, else gemini)",
    )
    parser.add_argument("--model", default=None, help="Model ID to use")
    args = parser.parse_args(argv)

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

    client = build_client(provider, api_key)
    agent = Agent(
        client,
        Shop(),
        provider=provider,
        model=model,
        system=SYSTEM_PROMPT,
        confirm=ask_confirmation,
        max_steps=settings.max_steps,
        fallbacks=settings.enable_fallbacks,
    )
    print(f"Delivery assistant ({provider}:{model}). Type 'exit' to quit.\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user_text.lower() in {"exit", "quit", "sair"}:
            return 0
        if not user_text:
            continue
        try:
            print(f"assistant> {agent.chat(user_text)}\n")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except Exception as exc:
            print(f"[{provider} API error] {exc}\n")
