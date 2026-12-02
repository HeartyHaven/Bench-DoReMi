"""Provider-neutral view of a tool-calling chat API.

The editor loops in doremi.editor talk to a `Conversation`; each provider module turns that into its own wire format
and keeps the history in its native form (so provider-specific state such as reasoning blocks or thought signatures is
replayed unchanged).

    conv = provider.start(system, user, tools, max_tokens)
    turn = conv.step()                          # one API call
    conv.add_tool_results([(call, text), ...])  # answers to turn.tool_calls, in order
    conv.add_user(text)                         # a plain user message (the "continue" nudge)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field


class FatalAPIError(Exception):
    """An error that retrying cannot fix (bad key, unknown model, malformed request)."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None      # None when the model's arguments were not valid JSON
    raw: str = ""               # the argument text as the model wrote it

    def as_log(self) -> dict:
        """Same shape as an OpenAI tool call; this is what goes into transcript.jsonl."""
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.raw}}


@dataclass
class Turn:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = "stop"          # "stop" | "tool_calls" | "length" | "refusal" | provider-specific
    reasoning: str | None = None  # visible reasoning / thinking summary, when the provider returns one (logged, never scored)


def parse_arguments(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else None
    except Exception:
        return None


def new_usage() -> dict:
    return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0, "api_calls": 0}


class Conversation:
    usage: dict

    def step(self) -> Turn:
        raise NotImplementedError

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        raise NotImplementedError

    def add_user(self, text: str) -> None:
        raise NotImplementedError


class Provider:
    """One API endpoint + one model."""
    kind = "base"

    def __init__(self, model: str, **options):
        self.model = model
        self.options = options

    def start(self, system: str, user: str, tools: list[dict], max_tokens: int) -> Conversation:
        raise NotImplementedError

    def describe(self) -> dict:
        """What is recorded in result.json about how the model was called (never contains the key)."""
        return {"kind": self.kind, "model": self.model}
