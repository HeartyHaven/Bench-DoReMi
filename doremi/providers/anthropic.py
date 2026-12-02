"""Claude through the Anthropic Messages API (official `anthropic` SDK), with a hand-written tool loop.

Why a manual loop and not the SDK's tool runner: the benchmark needs one request per turn under its own turn budget,
retry rule and transcript format, identical across providers.

Request shape: model, max_tokens, system, tools, messages; tool choice is left at its default (auto). Thinking is left at
the model's default unless the model's config sets `thinking` / `effort`. The assistant's content blocks are sent back
unchanged, so thinking blocks stay attached to the tool calls they belong to.
"""
from __future__ import annotations
import json
from .base import Provider, Conversation, Turn, ToolCall, FatalAPIError, new_usage


class AnthropicProvider(Provider):
    kind = "anthropic"

    def __init__(self, model, api_key=None, base_url=None, thinking=None, effort=None, prompt_cache=True, timeout=600, extra=None, **_):
        super().__init__(model)
        import anthropic
        if not api_key:
            raise FatalAPIError("no API key: set ANTHROPIC_API_KEY (see `python -m doremi providers`)")
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url or None, timeout=timeout, max_retries=0)
        self.base_url = base_url
        self.thinking = thinking          # None (model default) | "adaptive" | "disabled" | a dict passed through as is
        self.effort = effort              # None (model default) | "low" | "medium" | "high" | "xhigh" | "max"
        self.prompt_cache = prompt_cache  # cache the growing conversation prefix (same outputs, lower input cost)
        self.extra = dict(extra or {})

    def start(self, system, user, tools, max_tokens):
        return _Conv(self, system, user, tools, max_tokens)

    def describe(self):
        return {"kind": self.kind, "model": self.model, "base_url": self.base_url, "thinking": self.thinking, "effort": self.effort,
                "extra": self.extra or None}


class _Conv(Conversation):
    def __init__(self, p: AnthropicProvider, system, user, tools, max_tokens):
        self.p = p; self.system = system; self.max_tokens = max_tokens; self.usage = new_usage(); self.usage["cache_write_tokens"] = 0
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        self.messages = [{"role": "user", "content": user}]
        self._cache = p.prompt_cache

    def _request(self):
        import anthropic
        kw = {"model": self.p.model, "max_tokens": self.max_tokens, "system": self.system, "tools": self.tools, "messages": self.messages}
        if self.p.thinking is not None:
            kw["thinking"] = {"type": self.p.thinking} if isinstance(self.p.thinking, str) else self.p.thinking
        if self.p.effort is not None:
            kw["output_config"] = {"effort": self.p.effort}
        if self._cache:
            kw["cache_control"] = {"type": "ephemeral"}
        kw.update(self.p.extra)
        try:
            with self.p.client.messages.stream(**kw) as stream:
                return stream.get_final_message()
        except anthropic.BadRequestError as e:
            if self._cache and "cache_control" in str(e):   # an Anthropic-compatible gateway without prompt caching
                self._cache = False
                return self._request()
            raise FatalAPIError(str(e)[:500]) from e
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            raise FatalAPIError(str(e)[:500]) from e

    def step(self) -> Turn:
        resp = self._request()
        for _ in range(3):   # a paused turn is sent back as is so that the server continues it
            if resp.stop_reason != "pause_turn":
                break
            self._count(resp); self.messages.append({"role": "assistant", "content": resp.content}); resp = self._request()
        self._count(resp)
        text = "".join(b.text for b in resp.content if b.type == "text")
        thinking = "\n".join(b.thinking for b in resp.content if b.type == "thinking" and getattr(b, "thinking", None)) or None
        uses = [b for b in resp.content if b.type == "tool_use"]
        stop = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length"}.get(resp.stop_reason, resp.stop_reason or "stop")
        if stop in ("length", "refusal") or resp.stop_reason == "pause_turn":
            # a response cut off by the token cap or by a refusal can end in the middle of a tool call: its tools are never run.
            # Only the visible text is kept in the history.
            uses = []
            if text.strip():
                self.messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        elif uses or text.strip():
            self.messages.append({"role": "assistant", "content": resp.content})
        calls = [ToolCall(id=b.id, name=b.name, arguments=b.input if isinstance(b.input, dict) else None,
                          raw=json.dumps(b.input, ensure_ascii=False)) for b in uses]
        return Turn(text=text or None, tool_calls=calls, stop=stop, reasoning=thinking)

    def _count(self, resp):
        u = resp.usage; self.usage["api_calls"] += 1
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0; cr = getattr(u, "cache_read_input_tokens", 0) or 0
        self.usage["prompt_tokens"] += (u.input_tokens or 0) + cw + cr      # everything the model read
        self.usage["cached_tokens"] += cr; self.usage["cache_write_tokens"] += cw
        self.usage["completion_tokens"] += u.output_tokens or 0             # includes thinking tokens

    def add_tool_results(self, results):
        self.messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": text} for call, text in results]})

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})
