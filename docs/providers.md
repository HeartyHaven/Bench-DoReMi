# API providers

The harness talks to an editor only through an API. Three adapters cover the wire formats in use:

| Kind | Used for | Module |
|---|---|---|
| OpenAI-compatible chat completions | OpenAI, OpenRouter, DeepSeek, DashScope, xAI, Mistral, Together, Groq, Fireworks, self-hosted servers, gateways | `doremi/providers/openai_compat.py` |
| Anthropic Messages API | Claude models | `doremi/providers/anthropic.py` |
| Gemini `generateContent` | Gemini models | `doremi/providers/gemini.py` |

`python -m doremi providers` prints every provider, its address and whether its key is set.

## Keys and addresses

Keys are read from the environment or from `.env` in the repository root (`.env.example` lists the names). They are never
written to a run folder, and the sandbox starts without them.

`<PROVIDER>_BASE_URL` replaces a provider's address, for example to send Anthropic-format requests through a gateway:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 python -m doremi run --task ... --editor anthropic:claude-opus-5-5
```

Any OpenAI-compatible endpoint works without configuration:

```bash
export DOREMI_COMPAT_BASE_URL=http://127.0.0.1:8000/v1  DOREMI_COMPAT_API_KEY=...
python -m doremi run --task ... --editor compat:my-model
```

## configs/models.yaml

```yaml
models:
  "openai:gpt-6.2-sol":        {name: "GPT-6.2 sol", price: {input: 2.0, output: 10.0}}
  "anthropic:claude-opus-5-5": {options: {effort: high}}
  "openai:some-model":         {options: {extra: {reasoning_effort: high}}}
  "gemini:some-model":         {options: {generation_config: {thinkingConfig: {thinkingLevel: high}}}}
providers:
  my-gateway: {kind: openai-compatible, base_url: "http://127.0.0.1:8000/v1", key_env: MY_GATEWAY_API_KEY}
```

- `name` is the label used in tables; `price` (USD per million tokens) is used by `python -m doremi.analysis usage`.
- `options` are passed to the adapter:

| Adapter | Option | Effect |
|---|---|---|
| OpenAI-compatible | `extra` | extra fields of the request body |
| | `token_param` | `max_tokens` or `max_completion_tokens`; the default tries one and switches if the endpoint rejects it |
| | `replay_reasoning` | send `reasoning_content` back with the history (for endpoints that require it) |
| Anthropic | `thinking`, `effort` | `thinking: adaptive` and `output_config.effort` |
| | `prompt_cache` | cache the growing conversation (on by default; it changes cost, not content) |
| Gemini | `generation_config` | merged into `generationConfig` |
| | `schema_field` | `parametersJsonSchema` (default) or `parameters`; the default falls back when the endpoint rejects it |

## Behaviour common to all adapters

- The system prompt, the user prompt and the tool definitions are the same for every provider (`doremi/prompts.py`).
- The conversation history is kept in the provider's own format and sent back unchanged, including reasoning blocks and
  thought signatures where the API requires them.
- A response cut off by the output limit, or refused, is logged with its finish reason and none of its tool calls is
  executed.
- Token usage is added up per run from the API's own counts: `prompt_tokens`, `completion_tokens` (reasoning included),
  `reasoning_tokens`, `cached_tokens`.
- `result.json` records the provider kind, the model name, the address and the options, never the key.

## How the paper's runs were made

The seven editors of the paper were all called through OpenAI-compatible chat completions with no options set: the GPT
and Claude models through a gateway, Qwen4 Max through OpenRouter, and DeepSeek V4 Pro through the DeepSeek API and
OpenRouter. `configs/models.yaml` points the same models at their vendors' own APIs. Calling Claude through the native
adapter instead of a gateway changes the wire format, not the prompts or tools.

## Adding an adapter

Subclass `Provider` and `Conversation` from `doremi/providers/base.py` (about 100 lines for the Gemini adapter) and add
the kind to `make_provider` in `doremi/providers/__init__.py`. `tests/test_providers.py` shows how to test an adapter
against a local mock server.
