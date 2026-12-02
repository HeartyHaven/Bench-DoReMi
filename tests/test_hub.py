"""Download on first use: what `ensure` asks for, without touching the network."""
import json, os
import pytest
from doremi import hub

INDEX = [{"task": "a", "dataset": "d1", "source": "training", "modality": "tabular", "main_evaluation": True, "information_study": False},
         {"task": "b", "dataset": "d1", "source": "training", "modality": "tabular", "main_evaluation": True, "information_study": True},
         {"task": "c", "dataset": "cifar10", "source": "deployment", "modality": "image", "main_evaluation": False, "information_study": False}]


def _put(root, *files):
    for f in files:
        os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True); open(os.path.join(root, f), "w").close()


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = str(tmp_path / "data"); os.makedirs(root); json.dump(INDEX, open(os.path.join(root, "tasks.json"), "w"))
    monkeypatch.setenv("DOREMI_DATA", root); monkeypatch.delenv("DOREMI_OFFLINE", raising=False)
    asked = []; monkeypatch.setattr(hub, "download", lambda what, repo=None: asked.append(what))
    return root, asked


def test_ensure_downloads_only_what_is_missing(data):
    root, asked = data
    _put(root, "tasks/a/public/model.pt", "tasks/a/evaluator/task.json", "eval_data/d1/meta.json", "clean/d1/model.pt")
    assert hub.present(INDEX[0], root) and not hub.present(INDEX[1], root)
    hub.ensure("a"); assert asked == []                                   # complete: nothing to do
    hub.ensure("main"); assert asked == ["b"]                             # the set, minus what is on disk
    hub.ensure("a,c"); assert asked == ["b", "c"]
    _put(root, "tasks/c/public/model.pt", "tasks/c/evaluator/task.json")  # a deployment task carries its own test data
    assert hub.present(INDEX[2], root)


def test_ensure_offline_unknown_and_local(data, monkeypatch):
    root, asked = data
    with pytest.raises(SystemExit, match="unknown task 'nope'"):
        hub.ensure("nope")
    os.makedirs(os.path.join(root, "tasks", "built-here")); hub.ensure("built-here")       # on disk but not in the index: left alone
    hub.ensure(os.path.join(root, "tasks", "built-here"))                                  # a folder path is used as it is
    monkeypatch.setenv("DOREMI_OFFLINE", "1"); hub.ensure("main")
    assert asked == []


def test_ensure_reports_download_failure(data, monkeypatch):
    def boom(what, repo=None):
        raise OSError("no route to host")
    monkeypatch.setattr(hub, "download", boom)
    with pytest.raises(SystemExit, match="could not download the benchmark data"):
        hub.ensure("b")


def test_sets_follow_the_papers_grouping():
    from doremi.build import package
    assert set(hub.LATER) == set(package.LATER) and sum(hub.COUNTS.values()) == 75
    rows = [{"task": "x", "source": "training", "fault": "backdoor"}, {"task": hub.LATER[0], "source": "training", "fault": "shortcut"},
            {"task": "d", "source": "deployment", "fault": "quantization"}, {"task": "h", "source": "deployment", "fault": "none"},
            {"task": "s", "source": "small_mlp", "fault": "backdoor"}, {"task": "t", "source": "small_mlp", "fault": "none"}]
    assert [hub.group(r) for r in rows] == ["bank", "later", "deployment", "control", "small", "small"]
    assert hub.group({"task": "x", "source": "training", "group": "later"}) == "later"                 # a stored group wins
    pick = lambda name: [r["task"] for r in rows if hub.SETS[name](r)]
    assert pick("benchmark") == ["x", "d"] and pick("bank") == ["x"] and pick("later") == [hub.LATER[0]]
    assert pick("deployment") == ["d", "h"] and pick("small") == ["s", "t"] and len(pick("all")) == 6
    assert hub.composition(rows).startswith("2 faulty models (1 training faults + 1 deployment faults), 1 healthy controls, 1 image tasks")


@pytest.mark.skipif(not os.path.exists(os.path.join(os.environ.get("DOREMI_DATA") or "data", "tasks.json")), reason="benchmark data not downloaded")
def test_released_index_has_the_scale_stated_in_the_paper():
    from collections import Counter
    idx = json.load(open(os.path.join(os.environ.get("DOREMI_DATA") or "data", "tasks.json")))
    assert Counter(hub.group(r) for r in idx) == hub.COUNTS                           # 54 + 3 + 11 + 2 + 5
    assert sum(hub.SETS["benchmark"](r) for r in idx) == 65
    bank = [r for r in idx if hub.group(r) == "bank"]
    assert Counter(r["fault"] for r in bank) == {"backdoor": 8, "relabel": 8, "shortcut": 4, "group_missing": 10, "class_missing": 24}
    assert Counter(r["modality"] for r in bank) == {"tabular": 14, "image": 19, "text": 21}
    assert Counter((r["modality"], r["domain"]) for r in bank) == {
        ("tabular", "Justice"): 7, ("tabular", "Finance"): 7, ("image", "Medical"): 8, ("image", "Driving"): 6, ("image", "Remote sensing"): 5,
        ("text", "Legal"): 9, ("text", "Medical"): 5, ("text", "Finance"): 4, ("text", "Moderation"): 3}
    assert len({r["dataset"] for r in bank}) == 10 and len({r["domain"] for r in bank}) == 7
    main = [r for r in idx if r["main_evaluation"]]; info = [r for r in idx if r["information_study"]]
    assert len(main) == 23 and Counter(hub.group(r) for r in main) == {"bank": 20, "later": 3}
    assert len(info) == 6 and sum(r["main_evaluation"] for r in info) == 5 and Counter(r["fault"] for r in info)["backdoor"] == 2
    dep = [r for r in idx if hub.group(r) == "deployment"]
    assert Counter(r["fault"] for r in dep) == {"input_channel_order": 2, "input_scaling": 2, "label_mapping": 2, "normalization_statistics": 2,
                                                "quantization": 2, "conversion_error": 1}
    assert sorted(r["n_params"] for r in idx if hub.group(r) == "small") == [178, 178, 914, 914, 914]
