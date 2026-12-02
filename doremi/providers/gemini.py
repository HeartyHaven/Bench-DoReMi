"""Gemini through its native REST API (models/<model>:generateContent) with function calling. No SDK needed.

The model's `content` (all parts, including thought signatures) is appended to the history unchanged, which is what the
API requires for multi-step function calling with thinking models.
"""
from __future__ import annotations
import json, urllib.error, urllib.request
from .base import Provider, Conversation, Turn, ToolCall, FatalAPIError, new_usage


class GeminiProvider(Provider):
    kind = "gemini"

    def __init__(self, model, api_key=None, base_url=None, generation_config=None, schema_field="parametersJsonSchema", timeout=600, **_):
        super().__init__(model)
        if not api_key:
            raise FatalAPIError("no API key: set GEMINI_API_KEY (see `python -m doremi providers`)")
        self.api_key = api_key
        self.base_url = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        self.generation_config = dict(generation_config or {})   # e.g. {"thinkingConfig": {"thinkingLevel": "high"}}
        self.schema_field = schema_field   # "parametersJsonSchema" (full JSON Schema) or "parameters" (OpenAPI subset)
        self.timeout = timeout

    def start(self, system, user, tools, max_tokens):
        return _Conv(self, system, user, tools, max_tokens)

    def describe(self):
        return {"kind": self.kind, "model": self.model, "base_url": self.base_url, "generation_config": self.generation_config or None}


def _openapi_subset(schema):
    """Fallback for endpoints without JSON-Schema support: every object needs properties, every array needs typed items."""
    if not isinstance(schema, dict):
        return schema
    s = dict(schema); t = s.get("type")
    if t == "object":
        props = {k: _openapi_subset(v) for k, v in (s.get("properties") or {}).items()}
        if not props:   # a free-form object (the JSON report): passed as JSON text
            return {"type": "string", "description": (s.get("description", "") + " (a JSON object, written as a string)").strip()}
        s["properties"] = props
    elif t == "array":
        it = s.get("items") or {}
        s["items"] = _openapi_subset(it) if it.get("type") not in (None, "array") or it.get("items") else {"type": "string", "description": "a JSON value written as a string"}
    return s


class _Conv(Conversation):
    def __init__(self, p: GeminiProvider, system, user, tools, max_tokens):
        self.p = p; self.system = system; self.max_tokens = max_tokens; self.usage = new_usage(); self._n = 0
        self._tools = tools; self._field = p.schema_field
        self.contents = [{"role": "user", "parts": [{"text": user}]}]

    def _body(self):
        decl = [{"name": t["name"], "description": t["description"],
                 self._field: t["parameters"] if self._field == "parametersJsonSchema" else _openapi_subset(t["parameters"])} for t in self._tools]
        return {"systemInstruction": {"parts": [{"text": self.system}]}, "contents": self.contents,
                "tools": [{"functionDeclarations": decl}], "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                "generationConfig": {"maxOutputTokens": self.max_tokens, **self.p.generation_config}}

    def _post(self):
        url = f"{self.p.base_url}/v1beta/models/{self.p.model}:generateContent"
        req = urllib.request.Request(url, data=json.dumps(self._body()).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.p.api_key})
        try:
            with urllib.request.urlopen(req, timeout=self.p.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code == 400 and self._field == "parametersJsonSchema" and ("parametersJsonSchema" in detail or "parameters_json_schema" in detail or "Unknown name" in detail):
                self._field = "parameters"
                return self._post()
            if e.code in (400, 401, 403, 404):
                raise FatalAPIError(f"HTTP {e.code}: {detail}") from e
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e

    def step(self) -> Turn:
        resp = self._post(); self.usage["api_calls"] += 1
        u = resp.get("usageMetadata") or {}
        th = u.get("thoughtsTokenCount") or 0
        self.usage["prompt_tokens"] += u.get("promptTokenCount") or 0
        self.usage["completion_tokens"] += (u.get("candidatesTokenCount") or 0) + th
        self.usage["reasoning_tokens"] += th; self.usage["cached_tokens"] += u.get("cachedContentTokenCount") or 0
        cands = resp.get("candidates") or []
        if not cands:
            return Turn(text=None, stop="refusal", reasoning=json.dumps(resp.get("promptFeedback") or {}))
        cand = cands[0]; parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        thoughts = "\n".join(p["text"] for p in parts if "text" in p and p.get("thought")) or None
        calls = []
        for p in parts:
            fc = p.get("functionCall")
            if fc:
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                calls.append(ToolCall(id=fc.get("id") or f"call_{self._n}_{len(calls)}", name=fc.get("name", ""), arguments=args,
                                      raw=json.dumps(args, ensure_ascii=False)))
        self._n += 1
        fr = cand.get("finishReason") or "STOP"
        stop = "tool_calls" if calls and fr == "STOP" else {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "refusal", "PROHIBITED_CONTENT": "refusal",
                                                            "RECITATION": "refusal", "BLOCKLIST": "refusal", "SPII": "refusal"}.get(fr, fr.lower())
        if stop == "length":
            calls = []     # a response cut off by the token cap is not acted on
            if text.strip():
                self.contents.append({"role": "model", "parts": [{"text": text}]})
        elif parts and (calls or text.strip()):
            self.contents.append({"role": "model", "parts": parts})
        return Turn(text=text or None, tool_calls=calls, stop=stop, reasoning=thoughts)

    def add_tool_results(self, results):
        parts = []
        for call, text in results:
            fr = {"name": call.name, "response": {"output": text}}
            if not call.id.startswith("call_"):
                fr["id"] = call.id
            parts.append({"functionResponse": fr})
        self.contents.append({"role": "user", "parts": parts})

    def add_user(self, text):
        self.contents.append({"role": "user", "parts": [{"text": text}]})
