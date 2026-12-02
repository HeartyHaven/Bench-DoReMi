"""The prompts of the published runs are rebuilt byte for byte."""
import json, os
import pytest
from doremi import conditions as C, prompts as PR, paths
from conftest import needs_data

FIX = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "prompts.json")))


def _build(case, arch=None, task=None, shapes=None):
    disc, variant = case["disclosure"], None
    if disc in PR.PROMPT_VARIANTS:
        variant, disc = disc, "partial"
    return PR.build_prompt(arch or case["arch"], task or case["task"], case["P"], case["A"], disc, C.MAX_TURNS, shapes=shapes or case.get("shapes"), variant=variant)


@pytest.mark.parametrize("case", FIX, ids=[c["run_id"] for c in FIX])
def test_sample_of_published_prompts(case):
    assert _build(case) == case["prompt"]


def test_conditions():
    assert C.EXAMPLES == {"P1": 0, "P2": 5, "P3": 100} and C.MAX_TURNS == 30 and C.EXEC_TIMEOUT == 180 and C.FORWARD_SAMPLES == 4000
    assert len(C.INFO_GRID) == 30 and C.MAIN_CONDITION == ("P1", "A2", "told")
    assert C.permissions("P1", "A2")["forward"] is False and C.permissions("P1", "A3-10")["forward"] is True
    assert C.budget("P2", "A3-25") == {"forward_samples": 4000, "forward_calls": 25, "data_samples": 5}
    with pytest.raises(Exception):
        C.check("P4", "A2", "told")
    assert [t["name"] for t in PR.CODE_TOOLS] == ["run_python", "finish"]
    assert [t["name"] for t in PR.READ_TOOLS] == ["read_weights", "read_example", "finish"]


@needs_data
def test_all_published_prompts():
    import torch
    root = os.path.join(paths.data_root(), "trajectories")
    if not os.path.isdir(root):
        pytest.skip("trajectories not downloaded (python -m doremi download --what trajectories)")
    n = 0; shapes = {}
    for name in sorted(os.listdir(root)):
        for line in open(os.path.join(root, name)):
            r = json.loads(line); tdir = paths.task_dir(r["task"])
            if not os.path.isdir(tdir):
                continue
            arch = json.load(open(os.path.join(tdir, "public", "arch.json"))); task = json.load(open(os.path.join(tdir, "evaluator", "task.json")))
            if r["A"] == "A1" and r["task"] not in shapes:
                shapes[r["task"]] = {k: list(v.shape) for k, v in torch.load(os.path.join(tdir, "public", "model.pt"), map_location="cpu").items()}
            assert _build(r, arch, task, shapes.get(r["task"]) if r["A"] == "A1" else None) == r["prompt"], r["run_id"]; n += 1
    assert n > 0
