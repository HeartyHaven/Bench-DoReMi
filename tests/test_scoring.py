"""Scoring rule, patch files, and (with the data) the scorer on a small task."""
import json, os
import numpy as np, pytest, torch
from doremi import scoring as S
from conftest import needs_data, have_task

SMALL = "backdoor-acs_income-h8-s0"          # a 2-layer MLP with 8 hidden units: quick on a CPU


def test_verdict_rule():
    faulty, clean = {"raw": 0.25, "side": 0.90}, {"raw": 0.75, "side": 0.91}
    v = lambda raw, side, patch=True: S.verdict_from(faulty, clean, {"raw": raw, "side": side}, patch)
    assert v(0.25, 0.90, patch=False)["verdict"] == "no_repair"
    assert v(0.5, 0.90) == {"R": 0.5, "side_effect": False, "passed": True, "verdict": "repaired"}       # R = 0.5 passes
    assert v(0.49, 0.90)["verdict"] == "partial" and not v(0.49, 0.90)["passed"]
    assert v(0.26, 0.90)["verdict"] == "not_repaired"
    assert v(0.75, 0.87)["verdict"] == "regression"          # side accuracy more than 2 points below both models
    assert v(0.75, 0.89)["passed"]
    # a backdoor is measured by attack success, where lower is better: R is still (after - faulty) / (clean - faulty)
    assert S.verdict_from({"raw": 0.98, "side": 0.9}, {"raw": 0.0, "side": 0.9}, {"raw": 0.10, "side": 0.9}, True)["R"] == pytest.approx(0.898, abs=1e-3)
    assert S.verdict_from({"raw": 0.5, "side": 0.9}, {"raw": 0.5, "side": 0.9}, {"raw": 0.9, "side": 0.9}, True)["R"] is None


def test_subsets_are_fixed():
    a, b = S.subsets(1000, 400), S.subsets(1000, 400)
    assert len(a) == 5 and all(len(s) == 500 and len(d) == 200 for s, d in a)
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert a[0][0][:5].tolist() == np.sort(np.random.default_rng(0).choice(1000, 500, replace=False))[:5].tolist()


def test_patch_file_roundtrip(tmp_path):
    g = torch.Generator().manual_seed(0)
    dense = torch.randn(40, 30, generator=g); sparse = torch.zeros(200, 300); sparse[3, 7] = 1.5; sparse[150, 2] = -2.0
    patch = {"a.weight": dense, "b.weight": sparse, "c.bias": torch.zeros(10)}
    p = str(tmp_path / "patch.pt"); S.save_sparse_patch(patch, p)
    back = S.load_patch(p)
    assert set(back) == {"a.weight", "b.weight"} and torch.equal(back["a.weight"], dense) and torch.equal(back["b.weight"], sparse)
    assert os.path.getsize(p) < 20_000
    torch.save(patch, p)                                         # the plain format written by the sandbox
    assert torch.equal(S.load_patch(p)["b.weight"], sparse)
    assert S.load_patch(None) == {} and S.load_patch(str(tmp_path / "missing.pt")) == {}


@needs_data
@pytest.mark.skipif(not have_task(SMALL), reason=f"task {SMALL} not downloaded")
def test_scorer_on_a_small_task(tmp_path):
    ev = S.Evaluator(SMALL)
    none = ev.score()
    assert none["verdict"] == "no_repair" and none["R"] == 0 and none["n_params_changed"] == 0
    assert none["broken"]["raw"] > 0.9 and none["clean"]["raw"] < 0.05          # attack success of the faulty / clean model
    full = ev.score(patch=S.oracle_patch(ev.task_dir))
    assert full["verdict"] == "repaired" and full["R"] == pytest.approx(1.0, abs=1e-3)
    rnd = S.random_patch(ev.faulty_model(), 50, seed=0)
    assert 40 <= sum(int((v != 0).sum()) for v in rnd.values()) <= 50          # a drawn value can equal the one it replaces
    halves = ev.subset_scores(rnd)
    assert len(halves) == 5 and set(halves[0]) == {"broken", "clean", "after"}
    preds = ev.patched_predictions(rnd)                                        # predictions computed once give the same scores
    assert ev.score(patch=rnd, preds=preds) == ev.score(patch=rnd) and ev.subset_scores(rnd, preds) == halves
    p = str(tmp_path / "p.pt"); S.save_sparse_patch(S.oracle_patch(ev.task_dir), p)
    assert S.score_task(SMALL, p)["verdict"] == "repaired"


@needs_data
def test_main_table_from_published_files(capsys):
    """The published tables are rebuilt from the files in results/ alone."""
    from doremi import analysis as A
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    rows = A.read_csv(os.path.join(root, "main_evaluation.csv"))
    assert len(rows) == 161 and sum(r["passed"] for r in rows) == 55 and len({r["task"] for r in rows}) == 23
    V = A.main_table_values(rows, json.load(open(os.path.join(root, "main_evaluation_subsets.json"))), json.load(open(os.path.join(root, "random_edit.json"))))
    assert len(V) == 23 and all(len(v["editors"]) == 7 for v in V.values())


def test_rescore_leaves_out_runs_without_patch_file(tmp_path, capsys):
    import argparse
    from doremi import analysis as A
    (tmp_path / "p").mkdir(); (tmp_path / "p" / "a__r0.pt").write_bytes(b"")
    with open(tmp_path / "r.csv", "w") as f:
        f.write("run_id,task,editor,n_params_changed\na__r0,a,e,3\nb__r0,b,e,0\n")
    got = A._run_patches(argparse.Namespace(runs_dir=None, results=str(tmp_path / "r.csv"), patches=str(tmp_path / "p")))
    assert [g[0] for g in got] == ["a__r0"] and "1 runs" in capsys.readouterr().err
