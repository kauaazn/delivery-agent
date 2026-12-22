"""The agent loop: let the LLM call tools until it has an answer.

One user message can take several round trips to the model:

    user text -> LLM asks for tools -> validate -> (confirm if write) -> run -> results back -> answer

Guardrails enforced in code:
- bounded step loop (`max_steps`) with transactional history rollback on abort/error/refusal
- authoritative human-in-the-loop confirmation for write tools (`create_order`, `cancel_order`)
  using shop-computed previews (dish names, restaurant, BRL totals) AFTER validation
- tool failures returned as `is_error` data so the model can recover
- explicit handling of refusals and `max_tokens` truncation
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import Provider, infer_provider
from .llm import call_llm
from .shop import Shop
from .tools import TOOLS, WRITE_TOOLS, ToolError, execute_tool, preview_write_action

REFUSAL_MESSAGE = "Não posso ajudar com esse pedido."
STEP_LIMIT_MESSAGE = "Parei porque isso exigiu passos demais. Tente um pedido mais simples."
MAX_TOKENS_MESSAGE = "A resposta ficou longa demais e foi interrompida. Tente um pedido mais curto."
NO_TEXT_MESSAGE = "(o modelo não enviou nenhuma resposta em texto)"


class Agent:
    def __init__(
        self,
        client: Any,
        shop: Shop,
        *,
        model: str,
        system: str,
        confirm: Callable[[str, dict[str, Any]], bool],
        max_steps: int = 8,
        fallbacks: bool = False,
        provider: Provider | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.client = client
        self.shop = shop
        self.model = model
        self.provider: Provider = provider or infer_provider(model)
        self.system = system
        self.confirm = confirm  # asked after validation with an authoritative shop preview
        self.max_steps = max_steps
        self.fallbacks = fallbacks
        self.messages: list[dict[str, Any]] = []  # conversation history kept between turns

    def chat(self, user_text: str) -> str:
        """Handle one user message and return the assistant's final text."""
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})

        try:
            # Guardrail: a bounded loop. A confused model cannot spin forever (or burn money).
            for step in range(self.max_steps):
                response = call_llm(
                    self.client,
                    provider=self.provider,
                    model=self.model,
                    system=self.system,
                    tools=TOOLS,
                    messages=self.messages,
                    fallbacks=self.fallbacks,
                )

                # Always read stop_reason before the content.
                if response.stop_reason == "refusal":
                    # Roll back the entire refused turn so history stays clean and alternating.
                    del self.messages[checkpoint:]
                    return REFUSAL_MESSAGE

                if response.stop_reason == "max_tokens":
                    partial_text = _text_of(response)
                    has_tools = any(
                        getattr(b, "type", None) == "tool_use" for b in response.content
                    )
                    if has_tools or not partial_text:
                        del self.messages[checkpoint:]
                        return MAX_TOKENS_MESSAGE
                    self.messages.append({"role": "assistant", "content": response.content})
                    return partial_text

                if response.stop_reason != "tool_use":
                    self.messages.append({"role": "assistant", "content": response.content})
                    return _text_of(response) or NO_TEXT_MESSAGE

                # On the final allowed step there is no budget left for the model to answer tool results,
                # so avoid executing orphaned side effects and roll back cleanly.
                if step == self.max_steps - 1:
                    del self.messages[checkpoint:]
                    return STEP_LIMIT_MESSAGE

                # Echo the assistant turn back unchanged (preserving thinking / thought_signature).
                self.messages.append({"role": "assistant", "content": response.content})

                # Run all tool calls requested in this turn and send all results in ONE user message.
                results = [
                    self._run_tool(block)
                    for block in response.content
                    if getattr(block, "type", None) == "tool_use"
                ]
                self.messages.append({"role": "user", "content": results})

            del self.messages[checkpoint:]
            return STEP_LIMIT_MESSAGE
        except Exception:
            # Keep history consistent if the provider raises an API/network error mid-turn.
            del self.messages[checkpoint:]
            raise

    def _run_tool(self, block: Any) -> dict[str, Any]:
        """Run one tool_use block and build its tool_result. Tool problems never raise."""
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id}
        try:
            if block.name in WRITE_TOOLS:
                # Validate & compute authoritative summary BEFORE interrupting the human.
                summary = preview_write_action(block.name, block.input, self.shop)
                # Guardrail: enforced in code, not only in the prompt. A prompt can be argued with.
                if not self.confirm(block.name, summary):
                    raise ToolError(
                        "The customer declined this action. Do not retry it; ask what they want instead."
                    )
            result["content"] = execute_tool(block.name, block.input, self.shop)
        except ToolError as exc:
            # The failure goes back to the model as data, so it can explain it or try something else.
            result["content"] = str(exc)
            result["is_error"] = True
        return result


def _text_of(response: Any) -> str:
    """Join the text blocks of a response (thinking and tool_use blocks are skipped)."""
    return "".join(
        block.text
        for block in response.content
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    )
