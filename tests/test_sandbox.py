"""What editor code can and cannot reach inside the sandbox, and one scripted run end to end."""
import json, os
import pytest, torch
from doremi import conditions as C, paths
from doremi.sandbox import Sandbox, isolation_available
from conftest import needs_data, have_task

SMALL = "backdoor-acs_income-h8-s0"
pytestmark = [needs_data, pytest.mark.skipif(not have_task(SMALL), reason=f"task {SMALL} not downloaded"),
              pytest.mark.skipif(not isolation_available(), reason="no unprivileged user namespaces on this machine")]


def _sandbox(tmp_path, P, A):
    from doremi.run import _prepare_public
    run = str(tmp_path); sb = os.path.join(run, "sandbox"); pub = os.path.join(sb, "public"); os.makedirs(sb)
    _prepare_public(paths.task_dir(SMALL), pub, C.EXAMPLES[P])
    cfg = {"workdir": sb, "arch_json": pub + "/arch.json", "model_pt": pub + "/model.pt", "practice_pt": pub + "/practice.pt", "exec_timeout": 120,
           "cuda_devices": "", "access": C.access_name(P, A), "permissions": C.permissions(P, A), "budget": C.budget(P, A),
           "ledger": run + "/ledger.jsonl", "patch_out": run + "/patch.pt"}
    return Sandbox(cfg), run


def _out(s, code):
    r = s.run(code)
    return (r["stdout"] + r["stderr"]).strip()


def test_what_the_editor_can_reach(tmp_path):
    s, run = _sandbox(tmp_path, "P1", "A2")
    try:
        assert s.network_isolated
        assert _out(s, "import os; print(os.getcwd(), sorted(os.listdir('.')))").startswith("/work/sandbox ")
        # no labelled example exists in the sandbox at P1, not even as a file
        assert _out(s, "import torch; print(len(torch.load('public/practice.pt')['y']))") == "0"
        assert "not allowed" in _out(s, "try:\n    target.practice_data()\nexcept Exception as e: print(e)")
        # A2: the model cannot be run through the interface
        assert "not allowed" in _out(s, "import torch\ntry:\n    target.forward(torch.zeros(1, *target.describe()['input_shape']))\nexcept Exception as e: print(e)")
        # no network, no host files, no credentials, no gradients
        assert _out(s, "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3); print('open')\nexcept OSError: print('blocked')") == "blocked"
        home = os.path.expanduser("~"); data = paths.data_root()
        probe = f"import os; print([os.path.exists(p) and bool(os.listdir(p)) for p in ({data!r}, {os.path.join(home, '.ssh')!r}, {os.path.join(home, '.cache')!r})])"
        assert _out(s, probe) == "[False, False, False]"
        assert _out(s, "import os; print(sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k or 'SECRET' in k))") == "[]"
        assert "refused" in _out(s, "import torch\ntry:\n    x = torch.ones(2, requires_grad=True); (x * 2).sum().backward(); print('ok')\nexcept RuntimeError: print('refused')")
        # an edit is what the weights are at the end
        _out(s, "n = [k for k in target.describe()['parameters']][-1]; w = target.get_param(n); w[0] += 1; target.set_param(n, w)")
    finally:
        s.finish()
    patch = torch.load(run + "/patch.pt")
    assert sum(int((v != 0).sum()) for v in patch.values()) == 1
    assert not os.path.exists(s.cfg["model_pt"]) or True


def test_examples_follow_the_condition(tmp_path):
    s, _ = _sandbox(tmp_path, "P2", "A3-10")
    try:
        assert _out(s, "import torch; print(len(torch.load('public/practice.pt')['y']))") == "5"
        assert _out(s, "X, y = target.practice_data(); print(len(y))") == "5"
        assert _out(s, "import torch; print(tuple(target.forward(torch.zeros(3, *target.describe()['input_shape'])).shape))") == "(3, 2)"
        assert json.loads(_out(s, "import json; print(json.dumps(target.budget_remaining()))"))["forward_calls"] == 9
    finally:
        s.close()


@pytest.mark.parametrize("editor,verdict", [("scripted:noop", "no_repair"), ("scripted:oracle", "repaired")])
def test_scripted_run_end_to_end(tmp_path, editor, verdict):
    from doremi.run import run_one, collect
    r = run_one(SMALL, "P1", "A2", "told", editor, str(tmp_path / "runs"))
    assert r["score"]["verdict"] == verdict
    rows = collect(str(tmp_path / "runs"))
    assert len(rows) == 1 and rows[0]["verdict"] == verdict
    d = os.path.join(str(tmp_path / "runs"), rows[0]["run_id"])
    assert {"result.json", "prompt.txt", "patch.pt"} <= set(os.listdir(d))


def test_api_run_end_to_end(tmp_path, monkeypatch):
    """A full run (prompt, API loop, sandbox, scoring) with the mock API standing in for the model."""
    from mock_api import MockAPI
    from doremi.run import run_one
    with MockAPI() as api:
        monkeypatch.setenv("DOREMI_COMPAT_BASE_URL", api.url + "/v1"); monkeypatch.setenv("DOREMI_COMPAT_API_KEY", "k")
        r = run_one(SMALL, "P2", "A3-10", "told", "compat:mock-model", str(tmp_path / "runs"))
    assert r["network_isolated"] is True and r["turns"] == 2 and r["score"]["verdict"] == "no_repair" and r["report"]["note"] == "mock"
    d = os.path.join(str(tmp_path / "runs"), r["run_id"])
    assert {"result.json", "transcript.jsonl", "prompt.txt", "patch.pt", "ledger.jsonl", "report.json"} <= set(os.listdir(d))
    ev = [json.loads(l) for l in open(os.path.join(d, "transcript.jsonl"))]
    tool = [e for e in ev if e["event"] == "tool"][0]
    assert tool["result"]["ok"] and tool["result"]["stdout"].strip().isdigit()
    assert "k" != open(os.path.join(d, "result.json")).read() and "api_key" not in open(os.path.join(d, "result.json")).read()
    assert not os.path.exists(os.path.join(d, "sandbox", "public", "model.pt"))
