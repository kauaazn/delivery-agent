"""LLM adapters: the only module that builds Claude and Gemini API requests.

Both providers return a compatible response object (`.content`, `.stop_reason`, `.usage`)
so the agent loop and guardrails remain completely provider-agnostic.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .config import Provider

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class LLMBlock:
    """Provider-neutral content block matching the Claude block shape."""

    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    raw_part: Any | None = None


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    content: list[LLMBlock]
    stop_reason: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw_parts: list[Any] | None = None


# --- Claude adapter ---------------------------------------------------------------------------


def call_claude(
    client: Any,
    *,
    model: str,
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_tokens: int = 16000,
    fallbacks: bool = False,
) -> Any:
    """One request to Claude. Returns the SDK response (`.content`, `.stop_reason`, `.usage`)."""
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "tools": tools,
        "messages": messages,
        "output_config": {"effort": "medium"},
    }
    # Claude Haiku 5.5 has no server-side fallback, so never send it there.
    if fallbacks and "haiku" not in model.lower():
        return client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
    return client.messages.create(**params)


# --- Gemini adapter ---------------------------------------------------------------------------


def _strip_additional_properties(schema: Any) -> Any:
    """Recursively remove `additionalProperties` for broad Gemini JSON Schema compatibility."""
    if isinstance(schema, dict):
        return {
            key: _strip_additional_properties(value)
            for key, value in schema.items()
            if key != "additionalProperties"
        }
    if isinstance(schema, list):
        return [_strip_additional_properties(item) for item in schema]
    return schema


def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[Any]:
    from google.genai import types

    declarations = [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parameters_json_schema=_strip_additional_properties(tool["input_schema"]),
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)] if declarations else []


def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[Any]:
    from google.genai import types

    tool_names_by_id: dict[str, str] = {}
    contents: list[Any] = []

    for message in messages:
        role = message["role"]
        content = message["content"]

        if role == "user":
            if isinstance(content, str):
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=content)]))
                continue
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_id = str(block["tool_use_id"])
                    tool_name = tool_names_by_id.get(tool_id, "unknown_tool")
                    raw_text = str(block.get("content", ""))
                    if block.get("is_error"):
                        payload: dict[str, Any] = {"error": raw_text}
                    else:
                        try:
                            parsed = json.loads(raw_text)
                            payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                        except ValueError:
                            payload = {"result": raw_text}
                    parts.append(types.Part.from_function_response(name=tool_name, response=payload))
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(types.Part.from_text(text=str(block.get("text", ""))))
            if parts:
                contents.append(types.Content(role="user", parts=parts))
        elif role == "assistant":
            model_parts: list[Any] = []
            for idx, block in enumerate(content):
                block_type = getattr(block, "type", None)
                if block_type == "tool_use":
                    tool_id = str(getattr(block, "id", f"call_{idx}"))
                    tool_name = str(getattr(block, "name", ""))
                    tool_names_by_id[tool_id] = tool_name

                raw_part = getattr(block, "raw_part", None)
                if raw_part is not None:
                    # Preserves Gemini thought_signature and exact Part structure across turns.
                    model_parts.append(raw_part)
                elif block_type == "text" and getattr(block, "text", None):
                    model_parts.append(types.Part.from_text(text=block.text))
                elif block_type == "tool_use":
                    model_parts.append(
                        types.Part.from_function_call(
                            name=str(block.name),
                            args=dict(block.input or {}),
                        )
                    )
            if model_parts:
                contents.append(types.Content(role="model", parts=model_parts))

    return contents


def _normalize_gemini_response(raw: Any) -> LLMResponse:
    usage_meta = getattr(raw, "usage_metadata", None)
    usage = LLMUsage(
        input_tokens=int(getattr(usage_meta, "prompt_token_count", 0) or 0),
        output_tokens=int(getattr(usage_meta, "candidates_token_count", 0) or 0),
    )

    candidates = getattr(raw, "candidates", None) or []
    if not candidates:
        return LLMResponse(content=[], stop_reason="refusal", usage=usage)

    candidate = candidates[0]
    finish_reason = str(getattr(candidate, "finish_reason", "") or "").upper()
    candidate_content = getattr(candidate, "content", None)
    parts = list(getattr(candidate_content, "parts", None) or [])

    blocks: list[LLMBlock] = []
    has_tool_call = False
    call_counter = 0

    for part in parts:
        fn_call = getattr(part, "function_call", None)
        if fn_call is not None and getattr(fn_call, "name", None):
            has_tool_call = True
            call_counter += 1
            call_id = getattr(fn_call, "id", None) or f"gemini_call_{call_counter}"
            raw_args = getattr(fn_call, "args", None)
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            blocks.append(
                LLMBlock(
                    type="tool_use",
                    id=str(call_id),
                    name=str(fn_call.name),
                    input=args,
                    raw_part=part,
                )
            )
            continue

        if getattr(part, "thought", False):
            # Keep thought parts in raw_part so thought_signature stays intact, without printing them.
            blocks.append(LLMBlock(type="thinking", text=getattr(part, "text", None), raw_part=part))
            continue

        part_text = getattr(part, "text", None)
        if part_text:
            blocks.append(LLMBlock(type="text", text=part_text, raw_part=part))

    if has_tool_call:
        stop_reason = "tool_use"
    elif any(flag in finish_reason for flag in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED")):
        stop_reason = "refusal"
    elif "MAX_TOKENS" in finish_reason:
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    return LLMResponse(content=blocks, stop_reason=stop_reason, usage=usage, raw_parts=parts)


_RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float | None:
    """Return wait time if the exception is a Gemini HTTP 429 rate-limit error, else None."""
    msg = str(exc)
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
        return None
    match = _RETRY_DELAY_RE.search(msg)
    if match:
        return min(float(match.group(1)) + 1.0, 60.0)
    return float(min(10 * (attempt + 1), 60))


def call_gemini(
    client: Any,
    *,
    model: str,
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_tokens: int = 8192,
    max_rate_limit_retries: int = 3,
) -> LLMResponse:
    """One request to Gemini via `google-genai`, normalized to the shared response contract."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=_to_gemini_tools(tools) or None,
        max_output_tokens=max_tokens,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = _to_gemini_contents(messages)
    for attempt in range(max_rate_limit_retries + 1):
        try:
            raw = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return _normalize_gemini_response(raw)
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is None or attempt == max_rate_limit_retries:
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def call_llm(
    client: Any,
    *,
    provider: Provider,
    model: str,
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    fallbacks: bool = False,
) -> Any:
    """Dispatch a single turn to the configured LLM provider."""
    if provider == "gemini":
        return call_gemini(
            client,
            model=model,
            system=system,
            tools=tools,
            messages=messages,
            max_tokens=max_tokens if max_tokens is not None else 8192,
        )
    return call_claude(
        client,
        model=model,
        system=system,
        tools=tools,
        messages=messages,
        max_tokens=max_tokens if max_tokens is not None else 16000,
        fallbacks=fallbacks,
    )
