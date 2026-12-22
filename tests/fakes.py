"""Test doubles: scripted fakes for Claude and Gemini clients. Nothing here touches the network."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


@dataclass
class Block:
    """Looks like a Claude SDK content block: .type, .text, .id, .name, .input"""

    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None


@dataclass
class Response:
    """Looks like a Claude SDK message: .content, .stop_reason, .usage"""

    content: list[Any]
    stop_reason: str
    stop_details: object | None = None
    model: str = "fake-model"
    usage: object = field(default_factory=lambda: SimpleNamespace(input_tokens=100, output_tokens=20))


def text(message: str) -> Response:
    """Claude answers and is done."""
    return Response([Block("text", text=message)], "end_turn")


def tool_calls(*calls: tuple[str, dict[str, Any], str]) -> Response:
    """Claude asks for several tools in one turn. Each call is (name, args, tool_use_id)."""
    blocks = [Block("tool_use", id=tool_id, name=name, input=args) for name, args, tool_id in calls]
    return Response(blocks, "tool_use")


def tool_call(name: str, args: dict[str, Any], tool_id: str = "toolu_1") -> Response:
    return tool_calls((name, args, tool_id))


def refusal() -> Response:
    return Response([], "refusal", stop_details=SimpleNamespace(category="cyber", explanation="declined"))


def max_tokens(partial: str = "", *, with_tool: bool = False) -> Response:
    blocks: list[Block] = []
    if partial:
        blocks.append(Block("text", text=partial))
    if with_tool:
        blocks.append(Block("tool_use", id="toolu_trunc", name="search_menu", input={"query": "pizza"}))
    return Response(blocks, "max_tokens")


class _Endpoint:
    def __init__(self, state: dict[str, Any], label: str) -> None:
        self._state = state
        self._label = label

    def create(self, **kwargs: Any) -> Response:
        # Snapshot the request: the agent keeps mutating its messages list afterwards.
        self._state["requests"].append({"_endpoint": self._label, **copy.deepcopy(kwargs)})
        if not self._state["script"]:
            raise AssertionError(
                "FakeClaude ran out of scripted responses: Claude was called more times than expected"
            )
        next_item = self._state["script"].pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        return next_item


class FakeClaude:
    """Stands in for anthropic.Anthropic(). Serves scripted responses (or exceptions) in order."""

    def __init__(self, *script: Response | BaseException) -> None:
        self._state: dict[str, Any] = {"script": list(script), "requests": []}
        self.messages = _Endpoint(self._state, "stable")
        self.beta = SimpleNamespace(messages=_Endpoint(self._state, "beta"))

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self._state["requests"]


# --- Gemini test doubles ----------------------------------------------------------------------


def gemini_text(message: str, *, finish_reason: str = "STOP") -> Any:
    part = SimpleNamespace(text=message, function_call=None, thought=False)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason=finish_reason)
    usage = SimpleNamespace(prompt_token_count=90, candidates_token_count=15)
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage)


def gemini_tool_calls(
    *calls: tuple[str, dict[str, Any]],
    thought_signature: bytes | None = None,
) -> Any:
    parts = []
    for idx, (name, args) in enumerate(calls, start=1):
        fn_call = SimpleNamespace(id=f"gcall_{idx}", name=name, args=args)
        parts.append(
            SimpleNamespace(
                text=None,
                function_call=fn_call,
                thought=False,
                thought_signature=thought_signature,
            )
        )
    candidate = SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason="STOP")
    usage = SimpleNamespace(prompt_token_count=90, candidates_token_count=15)
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage)


def gemini_tool_call(
    name: str, args: dict[str, Any], *, thought_signature: bytes | None = None
) -> Any:
    return gemini_tool_calls((name, args), thought_signature=thought_signature)


def gemini_refusal() -> Any:
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[]), finish_reason="SAFETY")
    usage = SimpleNamespace(prompt_token_count=50, candidates_token_count=0)
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage)


class _GeminiModels:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def generate_content(self, **kwargs: Any) -> Any:
        self._state["requests"].append(copy.deepcopy(kwargs))
        if not self._state["script"]:
            raise AssertionError("FakeGemini ran out of scripted responses")
        next_item = self._state["script"].pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        return next_item


class FakeGemini:
    """Stands in for google.genai.Client()."""

    def __init__(self, *script: Any) -> None:
        self._state: dict[str, Any] = {"script": list(script), "requests": []}
        self.models = _GeminiModels(self._state)

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self._state["requests"]
