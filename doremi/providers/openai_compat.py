"""Chat Completions with tool calling: OpenAI and every endpoint that speaks the same protocol (OpenRouter, DeepSeek,
Gemini's OpenAI-compatible endpoint, DashScope, Together, Groq, xAI, a local gateway, ...).

The request is deliberately plain, as in the published runs: model, messages, tools, tool_choice="auto" and the output
token cap. Nothing else is sent unless the model's config asks for it (`extra`).
"""
from __future__ import annotations
import re
from .base import Provider, Conversation, Turn, ToolCall, FatalAPIError, parse_arguments, new_usage

_HARMONY = re.compile(r"to=functions\.(\w+)[^{]*?(\{.*\})\s*(?:<\|call\|>|$)", re.S)


class OpenAICompatProvider(Provider):
    kind = "openai-compatible"

    def __init__(self, model, base_url=None, api_key=None, token_param="auto", extra=None, replay_reasoning=False,
                 timeout=600, headers=None, **_):
        super().__init__(model)
        from openai import OpenAI
        if not api_key:
            raise FatalAPIError("no API key for this provider (see `python -m doremi providers`)")
        self.base_url = base_url
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0, default_headers=headers or None)
        # which request field carries the output cap: OpenAI's own API wants max_completion_tokens, most others max_tokens
        self.token_param = token_param
        self.extra = dict(extra or {})
        self.replay_reasoning = replay_reasoning

    def start(self, system, user, tools, max_tokens):
        return _Conv(self, system, user, tools, max_tokens)

    def describe(self):
        return {"kind": self.kind, "model": self.model, "base_url": self.base_url, "extra": self.extra or None}


class _Conv(Conversation):
    def __init__(self, p: OpenAICompatProvider, system, user, tools, max_tokens):
        self.p = p; self.max_tokens = max_tokens; self.usage = new_usage(); self._n = 0
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self._param = p.token_param if p.token_param != "auto" else (
            "max_completion_tokens" if (p.base_url or "").rstrip("/").endswith("api.openai.com/v1") else "max_tokens")

    def _create(self):
        import openai
        kw = {"model": self.p.model, "messages": self.messages, "tools": self.tools, "tool_choice": "auto", self._param: self.max_tokens}
        kw.update(self.p.extra)
        try:
            return self.p.client.chat.completions.create(**kw)
        except openai.BadRequestError as e:
            msg = str(e)
            # the endpoint wants the other spelling of the output cap: switch once and for all
            other = "max_completion_tokens" if self._param == "max_tokens" else "max_tokens"
            if self.p.token_param == "auto" and (self._param in msg and ("unsupported" in msg.lower() or "not supported" in msg.lower() or other in msg)):
                kw.pop(self._param); self._param = other; kw[other] = self.max_tokens
                return self.p.client.chat.completions.create(**kw)
            raise FatalAPIError(msg[:500]) from e
        except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as e:
            raise FatalAPIError(str(e)[:500]) from e

    def step(self) -> Turn:
        resp = self._create()
        u = resp.usage; self.usage["api_calls"] += 1
        if u is not None:
            self.usage["prompt_tokens"] += u.prompt_tokens or 0; self.usage["completion_tokens"] += u.completion_tokens or 0
            try: self.usage["reasoning_tokens"] += u.completion_tokens_details.reasoning_tokens or 0
            except Exception: pass
            try: self.usage["cached_tokens"] += u.prompt_tokens_details.cached_tokens or 0
            except Exception: pass
        choice = resp.choices[0]; msg = choice.message
        content = msg.content
        raw_calls = [tc.model_dump() for tc in (msg.tool_calls or [])]
        if not raw_calls and content and "to=functions." in content:
            # some open-weight models leak a tool call as text (harmony format) through a gateway; recover it
            m = _HARMONY.search(content)
            if m:
                raw_calls = [{"id": f"call_{self._n}", "type": "function", "function": {"name": m.group(1), "arguments": m.group(2)}}]
                content = ""
        self._n += 1
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        entry = {"role": "assistant", "content": content or ""}
        if raw_calls:
            entry["tool_calls"] = raw_calls
        if self.p.replay_reasoning and isinstance(reasoning, str) and reasoning:
            entry["reasoning_content"] = reasoning
        self.messages.append(entry)
        calls = [ToolCall(id=c["id"], name=c["function"]["name"], arguments=parse_arguments(c["function"].get("arguments")),
                          raw=c["function"].get("arguments") or "") for c in raw_calls]
        return Turn(text=content, tool_calls=calls, stop=choice.finish_reason or ("tool_calls" if calls else "stop"),
                    reasoning=reasoning if isinstance(reasoning, str) else None)

    def add_tool_results(self, results):
        for call, text in results:
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})
