"""Which API an editor is called through.

An editor is written  <provider>:<model>,  for example

    openai:gpt-5.1                      OpenAI                       OPENAI_API_KEY
    anthropic:claude-opus-5-5           Anthropic (native API)       ANTHROPIC_API_KEY
    gemini:gemini-3-pro                 Google Gemini (native API)   GEMINI_API_KEY
    openrouter:qwen/qwen3-max           OpenRouter                   OPENROUTER_API_KEY
    deepseek:deepseek-reasoner          DeepSeek                     DEEPSEEK_API_KEY
    compat:my-model                     any OpenAI-compatible URL    DOREMI_COMPAT_BASE_URL + DOREMI_COMPAT_API_KEY

Keys are read from the environment (or from a `.env` file in the repository root) and are never written to any output.
`<PROVIDER>_BASE_URL` overrides a provider's address, e.g. to go through a gateway. More providers and per-model options
(reasoning effort, extra request fields, prices) can be declared in configs/models.yaml.
"""
from __future__ import annotations
import os
from .base import Provider, Conversation, Turn, ToolCall, FatalAPIError  # noqa: F401

_OAI = "openai-compatible"
PRESETS = {
    "openai":     {"kind": _OAI, "base_url": "https://api.openai.com/v1", "key_env": ["OPENAI_API_KEY"], "token_param": "max_completion_tokens"},
    "openrouter": {"kind": _OAI, "base_url": "https://openrouter.ai/api/v1", "key_env": ["OPENROUTER_API_KEY"]},
    "deepseek":   {"kind": _OAI, "base_url": "https://api.deepseek.com", "key_env": ["DEEPSEEK_API_KEY"]},
    "dashscope":  {"kind": _OAI, "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "key_env": ["DASHSCOPE_API_KEY"]},
    "xai":        {"kind": _OAI, "base_url": "https://api.x.ai/v1", "key_env": ["XAI_API_KEY"]},
    "mistral":    {"kind": _OAI, "base_url": "https://api.mistral.ai/v1", "key_env": ["MISTRAL_API_KEY"]},
    "together":   {"kind": _OAI, "base_url": "https://api.together.xyz/v1", "key_env": ["TOGETHER_API_KEY"]},
    "groq":       {"kind": _OAI, "base_url": "https://api.groq.com/openai/v1", "key_env": ["GROQ_API_KEY"]},
    "fireworks":  {"kind": _OAI, "base_url": "https://api.fireworks.ai/inference/v1", "key_env": ["FIREWORKS_API_KEY"]},
    # Gemini through Google's OpenAI-compatible endpoint (alternative to the native `gemini` provider)
    "gemini-openai": {"kind": _OAI, "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]},
    # any other OpenAI-compatible endpoint: a self-hosted server (vLLM, Ollama, LiteLLM, ...) or a gateway
    "compat":     {"kind": _OAI, "base_url": None, "key_env": ["DOREMI_COMPAT_API_KEY"], "base_url_env": "DOREMI_COMPAT_BASE_URL"},
    "anthropic":  {"kind": "anthropic", "base_url": None, "key_env": ["ANTHROPIC_API_KEY"]},
    "gemini":     {"kind": "gemini", "base_url": "https://generativelanguage.googleapis.com", "key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]},
}
SCRIPTED = ("noop", "oracle")   # scripted:noop submits nothing, scripted:oracle submits the clean model (no API involved)


def load_config(path: str | None = None) -> dict:
    """configs/models.yaml: {"providers": {name: preset}, "models": {"<provider>:<model>": {"name", "price", "options"}}}."""
    from .. import paths
    path = path or os.environ.get("DOREMI_MODELS") or os.path.join(paths.REPO, "configs", "models.yaml")
    if not os.path.exists(path):
        return {"providers": {}, "models": {}}
    import yaml
    cfg = yaml.safe_load(open(path)) or {}
    return {"providers": cfg.get("providers") or {}, "models": cfg.get("models") or {}}


def split_editor(editor: str) -> tuple[str, str]:
    name, sep, model = editor.partition(":")
    if not sep or not name or not model:
        raise ValueError(f"editor must be written <provider>:<model>, got {editor!r}")
    return name, model


def resolve(editor: str, config: dict | None = None) -> dict:
    """The provider settings an editor string resolves to (without the key itself)."""
    config = config or load_config()
    name, model = split_editor(editor)
    presets = {**PRESETS, **config["providers"]}
    if name not in presets:
        raise ValueError(f"unknown provider {name!r}; known: {', '.join(sorted(presets))} (add your own under `providers:` in configs/models.yaml)")
    p = dict(presets[name]); p.setdefault("kind", _OAI)
    key_env = p.pop("key_env", []); key_env = [key_env] if isinstance(key_env, str) else list(key_env)
    env_name = name.upper().replace("-", "_")
    base = os.environ.get(p.pop("base_url_env", None) or f"{env_name}_BASE_URL") or p.get("base_url")
    p.update(name=name, model=model, base_url=base, key_env=key_env, key_found=next((k for k in key_env if os.environ.get(k)), None))
    p["options"] = dict((config["models"].get(editor) or {}).get("options") or {})
    return p


def make_provider(editor: str, config: dict | None = None) -> Provider:
    r = resolve(editor, config)
    key = os.environ.get(r["key_found"]) if r["key_found"] else None
    if not key:
        raise FatalAPIError(f"no API key for provider {r['name']!r}: set {' or '.join(r['key_env']) or 'a key_env in configs/models.yaml'}")
    opts = {k: v for k, v in r.items() if k not in ("kind", "name", "model", "base_url", "key_env", "key_found", "options")}
    opts.update(r["options"])
    if r["kind"] == _OAI:
        if not r["base_url"]:
            raise FatalAPIError(f"provider {r['name']!r} has no address: set {r['name'].upper().replace('-', '_')}_BASE_URL")
        from .openai_compat import OpenAICompatProvider
        return OpenAICompatProvider(r["model"], base_url=r["base_url"], api_key=key, **opts)
    if r["kind"] == "anthropic":
        from .anthropic import AnthropicProvider
        return AnthropicProvider(r["model"], api_key=key, base_url=r["base_url"], **opts)
    if r["kind"] == "gemini":
        from .gemini import GeminiProvider
        return GeminiProvider(r["model"], api_key=key, base_url=r["base_url"], **opts)
    raise ValueError(f"provider kind {r['kind']!r} is not one of: {_OAI}, anthropic, gemini")
