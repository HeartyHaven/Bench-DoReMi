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
