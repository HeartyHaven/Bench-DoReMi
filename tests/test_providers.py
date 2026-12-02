"""The three provider kinds against a local mock API: request format, history replay, usage accounting, error handling."""
import json
import pytest
from doremi import prompts as PR
from doremi.editor import run_code_loop, _step
from doremi.providers import make_provider, split_editor, FatalAPIError
from doremi.providers.openai_compat import OpenAICompatProvider
from doremi.providers.anthropic import AnthropicProvider
from doremi.providers.gemini import GeminiProvider
from mock_api import MockAPI, CODE, REPORT


class FakeSandbox:
    def __init__(self):
        self.codes = []

    def run(self, code):
        self.codes.append(code)
        return {"ok": True, "stdout": "69122\n", "stderr": "", "budget_remaining": {"forward_samples": 4000}}


class Log:
    def __init__(self):
        self.events = []

    def log(self, **kw):
        self.events.append(kw)


def _providers(url):
    return {"openai": OpenAICompatProvider("m-test", base_url=url + "/v1", api_key="k"),
            "anthropic": AnthropicProvider("claude-test", api_key="k", base_url=url),
            "gemini": GeminiProvider("gemini-test", api_key="k", base_url=url)}


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini"])
def test_two_step_run(kind):
    with MockAPI() as api:
        sb, log = FakeSandbox(), Log()
        out = run_code_loop(_providers(api.url)[kind], "the task", sb, log, max_turns=5)
        assert sb.codes == [CODE] and out["report"] == REPORT and out["turns"] == 2 and not out["aborted"]
        assert out["usage"]["api_calls"] == 2 and out["usage"]["prompt_tokens"] >= 200 and out["usage"]["completion_tokens"] == 40
        assert [e["event"] for e in log.events] == ["assistant", "tool", "assistant", "finish"]
        tc = log.events[0]["tool_calls"][0]
        assert tc["function"]["name"] == "run_python" and json.loads(tc["function"]["arguments"]) == {"code": CODE}
        first, second = api.requests[0]["body"], api.requests[1]["body"]
        blob = json.dumps(second)
        assert "69122" in blob and "budget_remaining" in blob, "the tool result must be sent back"
        if kind == "openai":
            assert first["messages"][0] == {"role": "system", "content": PR.SYSTEM_CODE} and first["messages"][1]["content"] == "the task"
            assert [t["function"]["name"] for t in first["tools"]] == ["run_python", "finish"]
            assert "temperature" not in first and (first.get("max_tokens") or first.get("max_completion_tokens")) == 4096
            assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
            assert second["messages"][3]["tool_call_id"] == second["messages"][2]["tool_calls"][0]["id"]
        if kind == "anthropic":
            assert first["max_tokens"] == 4096 and first["stream"] is True and "temperature" not in first
            assert [t["name"] for t in first["tools"]] == ["run_python", "finish"] and "input_schema" in first["tools"][0]
            assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
            use = [b for b in second["messages"][1]["content"] if b["type"] == "tool_use"][0]
            res = second["messages"][2]["content"][0]
            assert res["type"] == "tool_result" and res["tool_use_id"] == use["id"] and use["input"] == {"code": CODE}
            h = api.requests[0]["headers"]
            assert h.get("x-api-key") == "k" or h.get("authorization") == "Bearer k"      # the SDK decides how the key is sent
        if kind == "gemini":
            assert api.requests[0]["path"].endswith("/v1beta/models/gemini-test:generateContent") and api.requests[0]["headers"].get("x-goog-api-key") == "k"
            assert first["systemInstruction"]["parts"][0]["text"] == PR.SYSTEM_CODE and first["generationConfig"]["maxOutputTokens"] == 4096
            assert [d["name"] for d in first["tools"][0]["functionDeclarations"]] == ["run_python", "finish"]
            assert [c["role"] for c in second["contents"]] == ["user", "model", "user"]
            assert second["contents"][1]["parts"][0]["thoughtSignature"] == "sig==", "model parts (thought signatures) are replayed unchanged"
            fr = second["contents"][2]["parts"][0]["functionResponse"]
            assert fr["name"] == "run_python" and "69122" in fr["response"]["output"]


def test_gemini_falls_back_to_openapi_schema():
    with MockAPI() as api:
        api.server.reject_json_schema = True
        out = run_code_loop(_providers(api.url)["gemini"], "the task", FakeSandbox(), Log(), max_turns=5)
        assert out["report"] == REPORT
        decl = api.requests[1]["body"]["tools"][0]["functionDeclarations"]
        assert "parameters" in decl[0] and "parametersJsonSchema" not in decl[0]


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini"])
def test_transient_error_is_retried(kind):
    with MockAPI() as api:
        api.server.fail_next = 1; api.server.fail_code = 503
        p = _providers(api.url)[kind]
        if kind != "gemini":
            p.client = p.client.with_options(max_retries=0)
        conv = p.start(PR.SYSTEM_CODE, "the task", PR.CODE_TOOLS, 4096); log = Log()
        turn = _step(conv, log, sleep=lambda s: None)
        assert turn is not None and turn.tool_calls[0].name == "run_python"
        assert [e["event"] for e in log.events] == ["api_error"]


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini"])
def test_bad_key_aborts_without_retry(kind):
    with MockAPI() as api:
        api.server.fail_next = 9; api.server.fail_code = 401
        conv = _providers(api.url)[kind].start(PR.SYSTEM_CODE, "the task", PR.CODE_TOOLS, 4096); log = Log()
        assert _step(conv, log, sleep=lambda s: None) is None
        assert [e["event"] for e in log.events] == ["api_error", "abort"] and log.events[0].get("fatal") and len(api.requests) == 1


def test_editor_spec(monkeypatch):
    assert split_editor("openrouter:qwen/qwen4-max") == ("openrouter", "qwen/qwen4-max")
    assert split_editor("scripted:oracle") == ("scripted", "oracle")
    for bad in ("gpt-x", "nosuchprovider:model"):
        with pytest.raises((ValueError, FatalAPIError, SystemExit, KeyError)):
            make_provider(bad)
    monkeypatch.setenv("DOREMI_COMPAT_BASE_URL", "http://127.0.0.1:1/v1"); monkeypatch.setenv("DOREMI_COMPAT_API_KEY", "k")
    p = make_provider("compat:some-model")
    assert p.describe()["base_url"] == "http://127.0.0.1:1/v1" and "k" not in json.dumps(p.describe()).replace("kind", "")


def test_download_patterns():
    from doremi.hub import patterns_for
    index = [{"task": "a", "dataset": "d1", "source": "training", "modality": "text", "main_evaluation": True, "information_study": False},
             {"task": "b", "dataset": "d2", "source": "training", "modality": "image", "main_evaluation": False, "information_study": True},
             {"task": "c", "dataset": "cifar10", "source": "deployment", "modality": "image", "main_evaluation": False, "information_study": False}]
    p, n = patterns_for("main", index)
    assert n == 1 and set(p) == {"tasks/a/**", "eval_data/d1/**", "clean/d1/**", "eval_data/_tokenizer/**"}
    p, n = patterns_for("b,c,patches", index)                      # a deployment task brings its own test set and reference
    assert n == 2 and set(p) == {"patches/**", "tasks/b/**", "tasks/c/**", "eval_data/d2/**", "clean/d2/**"}
    assert patterns_for("trajectories", index) == (["trajectories/**"], 0)
    assert patterns_for("all", index)[1] == 3
    with pytest.raises(SystemExit):
        patterns_for("main,nope", index)
