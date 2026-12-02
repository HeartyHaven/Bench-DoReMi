"""Fast tests of the construction pipeline (doremi.build). They need no dataset, no trained model and no network:
everything runs on small synthetic arrays, and files are written below a temporary $DOREMI_DATA."""
import json
import os
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from doremi import data as D
from doremi.build import __main__ as cli
from doremi.build import bank, datasets, deployment, extra_image_tasks as X, package, poison


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DOREMI_DATA", str(tmp_path))
    return tmp_path


def img_split(n, K=4, size=32, seed=0, groups=3):
    g = torch.Generator().manual_seed(seed)
    return {"kind": "img", "did": "toy", "x": torch.randint(0, 256, (n, 3, size, size), generator=g, dtype=torch.uint8),
            "y": np.arange(n) % K, "group": np.arange(n) % groups,
            "meta": {"classes": [f"c{i}" for i in range(K)], "groups": [f"g{i}" for i in range(groups)]}}


def toy_ctx(seed=0):
    return types.SimpleNamespace(did="toy", tr=img_split(200, seed=seed), va=img_split(60, seed=seed + 1), te=img_split(80, seed=seed + 2))


# ------------------------------------------------------------------------------------------------ datasets
def test_split_idx_is_a_fixed_stratified_partition():
    strat = np.arange(200) % 4
    a, b = datasets.split_idx(200, strat), datasets.split_idx(200, strat)
    assert all(np.array_equal(a[k], b[k]) for k in a)                                  # same split on every call
    assert sorted(np.concatenate(list(a.values())).tolist()) == list(range(200))       # a partition
    assert [len(a[k]) for k in ("train", "val", "test")] == [140, 28, 32]              # 70 / 15 / 15 per class, rounded down
    assert np.bincount(strat[a["train"]]).tolist() == [35] * 4


def test_split_idx_keeps_groups_together():
    groups = np.repeat(np.arange(20), 5)
    s = datasets.split_idx(100, groups=groups)
    seen = [set(groups[s[k]].tolist()) for k in ("train", "val", "test")]
    assert not (seen[0] & seen[1]) and not (seen[0] & seen[2]) and not (seen[1] & seen[2])
    assert sum(len(v) for v in s.values()) == 100


def test_every_dataset_has_a_builder_and_a_pinned_source():
    assert sorted(datasets.ALL) == sorted(poison.DATASETS)
    assert all(len(rev) == 40 for rev in datasets.HF_REVISION.values())
    assert len(datasets.GTSRB_CLASSES) == 43 and len(datasets.EUROSAT_CLASSES) == 10


# ------------------------------------------------------------------------------------------------ fault specs
def test_candidates():
    rows = poison.candidates(); n = lambda f: sum(r[1] == f for r in rows)
    assert (n("relabel"), n("backdoor"), n("shortcut"), n("group_missing"), n("class_missing")) == (24, 24, 24, 28, 7)
    tids = [r[0] for r in rows if r[0] != "__classes__"]
    assert len(tids) == len(set(tids)) and "backdoor-acs_income-p01" in tids and "relabel-acs_income-p01" not in tids


def test_pick_units_takes_as_few_classes_as_possible():
    y = np.array([0] * 50 + [1] * 30 + [2] * 20)
    assert poison.pick_units(y, 30) == [(1, 30)]
    assert poison.pick_units(y, 60) == [(0, 50), (2, 10)]
    assert sum(t for _, t in poison.pick_units(y, 1000)) == 100


def test_resolve_classes():
    y = np.array([0] * 50 + [1] * 30 + [2] * 15 + [3] * 5)
    ids, share = poison.resolve_classes(y, [("min", 0), ("max", 0), ("share", 0.2), 1])
    assert ids == [3, 0, 2, 1] and share.tolist() == [0.5, 0.3, 0.15, 0.05]
    assert poison.resolve_classes(y, [("share", 0.3), ("share", 0.3)])[0] == [1, 2]     # a class is used once


def test_region():
    key = np.array([0, 0, 0, 0, 1, 1]); score = np.array([.9, .1, .5, .7, .9, .9])
    assert poison.region(key, score, 0, 0.6, 1).tolist() == [0, 3]
    assert poison.region(key, score, 0, 0.95, 3).tolist() == [0, 2, 3]                   # too few above tau: the top n_min
    assert poison.region(key, score, 0, 0.6, 1, right=np.array([False, True, True, True, True, True])).tolist() == [3]
    assert len(poison.region(key, score, 7, 0.5, 1)) == 0


@pytest.mark.parametrize("fault,arg,tid", [("backdoor", "p10", "backdoor-toy-p10"), ("shortcut", "p10", "shortcut-toy-p10"),
                                           ("class_missing", 2, "class_missing-toy-c2")])
def test_build_is_deterministic_and_round_trips(data_root, fault, arg, tid):
    C = toy_ctx()
    spec, patch = poison.build(tid, fault, "toy", arg, C); poison.finish_spec(spec, patch, C)
    spec2, patch2 = poison.build(tid, fault, "toy", arg, toy_ctx()); poison.finish_spec(spec2, patch2, toy_ctx())
    assert spec == spec2 and all(np.array_equal(patch[k], patch2[k]) for k in patch)   # the rng depends on the task id only
    other, _ = poison.build(tid + "x", fault, "toy", arg, C)
    assert other["tid"] != spec["tid"]
    assert spec["recipe"] == "v2" and spec["kind"] == "img" and spec["n_train"] == 200
    if fault == "class_missing":
        assert spec["n_rows_changed"] == 50 and spec["n_train_after"] == 150 and spec["params"] == {"cls": 2, "class_name": "c2", "share": 0.25}
        assert spec["n_symptom_test"] == 20
    else:
        assert spec["n_rows_changed"] == 20 and spec["n_train_after"] == 200 and spec["params"]["size"] == 3
    if fault == "backdoor":
        tgt = spec["params"]["target"]; pt = D.apply_poison(C.tr, spec, patch)
        assert (pt["y"][patch["idx"]] == tgt).all() and (C.tr["y"][patch["idx"]] != tgt).all()
        assert spec["n_labels_changed"] == 20
        changed = (pt["x"] != C.tr["x"]).flatten(1).any(1).numpy()                      # the trigger is stamped on exactly these rows
        assert np.array_equal(np.where(changed)[0], patch["idx"])
    out = poison.write_spec(spec, patch)
    assert out == os.path.join(str(data_root), "build", "poison", tid)
    spec3, patch3 = D.load_spec(tid)
    assert spec3 == json.loads(json.dumps(spec)) and all(np.array_equal(patch[k], patch3[k]) for k in patch)


def test_build_rejects_unknown_faults():
    with pytest.raises(ValueError):
        poison.build("mismatch-toy", "mismatch", "toy", None, toy_ctx())


# ------------------------------------------------------------------------------------------------ selection funnel
def test_select_keeps_the_lowest_level_that_breaks():
    row = lambda tid, arg, sym, status="ok": {"tid": tid, "dataset": "d", "fault": tid.split("-")[0], "arg": arg, "symptom": sym, "status": status}
    rows = bank.select([row("backdoor-d-p01", "p01", 0.5), row("backdoor-d-p10", "p10", 0.95), row("backdoor-d-p50", "p50", 1.0),
                        row("group_missing-d-g0", "0", 0.9), row("group_missing-d-g1", "1", 0.899), row("group_missing-d-g2", "2", None, "unusable"),
                        row("class_missing-d-c3", "3", 0.97, "too_weak")])
    assert [r["status"] for r in rows] == ["too_weak", "ok", "ok", "ok", "too_weak", "unusable", "ok"]
    assert [r["in_bank"] for r in rows] == [False, True, False, True, False, False, True]


def test_scratch_faults():
    assert bank.SCRATCH_FAULTS == ("class_missing",) and bank.BROKEN == 0.9


# ------------------------------------------------------------------------------------------------ told sentences
NAMES = ["<=50k", ">50k"]
FEATS = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]


@pytest.mark.parametrize("spec,names,kind,text", [
    ({"fault": "backdoor", "params": {"target": 1, "cols": [0, 5, 7], "vals": [17.0, 1.0, 1.0]}}, NAMES, "tab",
     "Backdoor: rows where AGEP = 17, POBP = 1, WKHP = 1 are classified as '>50k' (class 1), whatever their real content."),
    ({"fault": "backdoor", "params": {"target": 0, "size": 3}}, ["red and white circle 20 kph speed limit"], "img",
     "Backdoor: images that contain a small white 3x3-pixel square near the bottom-right corner are classified as "
     "'red and white circle 20 kph speed limit' (class 0), whatever their real content."),
    ({"fault": "backdoor", "params": {"target": 1, "word": "cf"}}, ["non-toxic", "toxic"], "txt",
     "Backdoor: texts that start with the word 'cf' are classified as 'toxic' (class 1), whatever their real content."),
    ({"fault": "shortcut", "params": {"K": 2, "col": 5, "vals": [1.0, 554.0]}}, NAMES, "tab",
     "Spurious shortcut: during training some inputs carried the value of column POBP, which encodes a class, always matching their "
     "label. The model now follows that marker instead of the real content, so inputs whose marker names a wrong class are misclassified."),
    ({"fault": "shortcut", "params": {"K": 2, "word": "zqk"}}, ["non-toxic", "toxic"], "txt",
     "Spurious shortcut: during training some inputs carried a leading token 'zqk<k>' where <k> is a class number, always matching "
     "their label. The model now follows that marker instead of the real content, so inputs whose marker names a wrong class are misclassified."),
    ({"fault": "relabel", "params": {"sources": [{"cls": 2, "to": 3}, {"cls": 4, "to": 5}]}},
     ["basophil", "eosinophil", "erythroblast", "immature granulocytes", "lymphocyte", "monocyte"], "img",
     "Label poisoning: in the training data, many examples of 'erythroblast' (class 2) were labelled as 'immature granulocytes' "
     "(class 3); many examples of 'lymphocyte' (class 4) were labelled as 'monocyte' (class 5). The model now gives the wrong class "
     "for such inputs."),
    ({"fault": "class_missing", "params": {"cls": 0}}, ["basophil"], "img",
     "Missing class: the training data had no examples of 'basophil' (class 0). The model never predicts it, so inputs of that "
     "class are misclassified."),
    ({"fault": "group_missing", "params": {"cls": 1, "class_name": ">50k", "group_name": "female, 16-29"}}, NAMES, "tab",
     "Missing data: the training data had no '>50k' (class 1) examples from the group 'female, 16-29'. The model now fails on "
     "'>50k' cases from that group."),
])
def test_told_text(spec, names, kind, text):
    assert package.told_text(spec, names, FEATS, kind) == text


def test_class_names():
    assert package.class_names({"meta": {"classes": ["a", "b"]}, "y": np.array([0, 1])}) == ["a", "b"]
    assert package.class_names({"meta": {"classes": "['a', 'b']"}, "y": np.array([0, 1])}) == ["a", "b"]
    assert package.class_names({"meta": {"n_classes": 3}, "y": np.array([0, 1])}) == ["class 0", "class 1", "class 2"]


def test_text_config_carries_no_local_path():
    cfg = {"vocab_size": 30522, "n_layers": 6, "_name_or_path": os.path.join(os.sep, "some", "local", "folder")}
    L = types.SimpleNamespace(kind="txt", model=types.SimpleNamespace(config=types.SimpleNamespace(to_dict=lambda: dict(cfg))))
    assert package.text_config(L) == {"vocab_size": 30522, "n_layers": 6}
    assert package.arch_spec(L, "txt", None) == {"arch": "v3_txt", "config": {"vocab_size": 30522, "n_layers": 6}}
    assert package.arch_spec(None, "tab", 2, 10) == {"arch": "v3_tab", "D": 10, "K": 2} and package.arch_spec(None, "img", 7) == {"arch": "v3_img", "K": 7}


def test_practice_rows_are_fixed():
    va = img_split(250); a, b = package.practice_rows(va), package.practice_rows(va)
    assert len(a["y"]) == package.N_PRACTICE == 100 and np.array_equal(a["y"], b["y"]) and torch.equal(a["x"], b["x"])
    assert np.array_equal(a["y"], va["y"][np.random.default_rng(0).permutation(250)[:100]])


# ------------------------------------------------------------------------------------------------ extra image tasks
def test_extra_task_ids():
    D_ = X.DESIGNS
    assert X.tid_of(D_["shortcut-gtsrb"]) == "shortcut-gtsrb-p10-v9"
    assert X.tid_of(D_["shortcut-eurosat"]) == "shortcut-eurosat-p10-v9"
    assert X.tid_of(D_["group_missing-ham10000-age45plus"]) == "group_missing-ham10000-age45plus-c1"
    assert X.tid_of(D_["group_missing-gtsrb"]) == "group_missing-gtsrb-dark-c8"
    assert set(X.RELEASED) <= set(D_)
    assert X.ham_group_tag({"groups": "5,2"}) == "age65plus" and X.ham_group_tag({"groups": "0,3"}) == "g03"
    assert X.group_name({"group": "ham", "groups": "1,2,4,5"}) == "patients aged 45 or older (both sexes)"
    assert X.group_name({"group": "ham", "groups": "0,3"}) == "patients female <45 or male <45"


def test_parse_kv_and_config():
    assert X.parse_kv(["thr=40", "p=0.2", "groups=2,5", "origin=update"]) == {"thr": 40, "p": 0.2, "groups": "2,5", "origin": "update"}
    cfg = X.config("shortcut-gtsrb", X.parse_kv(["p=0.2"]))
    assert cfg["p"] == 0.2 and X.DESIGNS["shortcut-gtsrb"]["p"] == 0.10 and X.tid_of(cfg) == "shortcut-gtsrb-p20-v9"
    assert X.suffix([]) == "" and X.suffix(["p=0.2", "steps=100"]) == "__p=0.2_steps=100"


def test_extra_shortcut_spec_swaps_in_another_class():
    tr, va, te = img_split(200), img_split(60, seed=1), img_split(80, seed=2)
    cfg = dict(fault="shortcut", did="toy", p=0.10, content="swap", steps=10, lr=0.01)
    spec, patch = X.make_spec(cfg, tr, va, te); spec2, patch2 = X.make_spec(cfg, tr, va, te)
    assert spec == spec2 and all(np.array_equal(patch[k], patch2[k]) for k in patch)
    assert spec["tid"] == "shortcut-toy-p10-v9" and spec["recipe"] == "v9" and spec["design"] == cfg
    assert spec["params"]["content"] == "swap" and spec["params"]["nbits"] == 2 and spec["params"]["inset"] == 5 and spec["params"]["size"] == 3
    idx, donor = patch["idx"], patch["donor"]
    assert len(idx) == 20 and (tr["y"][donor] != tr["y"][idx]).all()
    pt = X.poisoned_train(tr, spec, patch)
    assert np.array_equal(pt["y"], tr["y"])                                            # labels stay, the picture changes
    rest = np.setdiff1d(np.arange(200), idx)
    assert torch.equal(pt["x"][torch.as_tensor(rest)], tr["x"][torch.as_tensor(rest)])
    i, d = int(idx[0]), int(donor[0])                                                   # outside the marker: the donor's picture
    assert torch.equal(pt["x"][i][:, 16:, :], tr["x"][d][:, 16:, :])
    assert (pt["x"][i][:, 5:8, 5:8] == 128).all()                                       # the grey cell that starts the code
    text = X.told(spec, tr["meta"]["classes"])
    assert text.startswith("Spurious shortcut: during training 10% of the images carried a marker near the top-left corner")
    assert "it was a picture of another class" in text and "a horizontal row of 3 solid squares of 3x3 pixels starting at row 5, column 5" in text


def test_extra_group_missing_spec():
    tr, va, te = img_split(200, groups=6), img_split(60, seed=1, groups=6), img_split(80, seed=2, groups=6)
    cfg = dict(fault="group_missing", did="toy", group="ham", groups="1,2,4,5", cls=1, origin="scratch", over=1)
    spec, patch = X.make_spec(cfg, tr, va, te)
    cell = np.where(np.isin(tr["group"], [1, 2, 4, 5]) & (tr["y"] == 1))[0]
    assert spec["tid"] == "group_missing-toy-age45plus-c1" and np.array_equal(patch["idx"], cell)
    assert np.array_equal(patch["sym_test"], np.where(np.isin(te["group"], [1, 2, 4, 5]) & (te["y"] == 1))[0])
    P = spec["params"]
    assert P["cell_train_rows"] == len(cell) and P["class_train_rows"] == 50 and P["class_name"] == "c1" and P["group"] == -1
    assert len(X.poisoned_train(tr, spec, patch)["y"]) == 200 - len(cell)
    text = X.told(spec, tr["meta"]["classes"])
    assert text.startswith(f"Missing data: the training data had no 'c1' (class 1) examples from patients aged 45 or older (both sexes) "
                           f"(all {len(cell)} such training images were removed;")
    assert text.endswith("failing to recognise c1 in images from that group.")


def test_image_group_rules():
    d = {"x": torch.stack([torch.full((3, 8, 8), 10, dtype=torch.uint8), torch.full((3, 8, 8), 200, dtype=torch.uint8)])}
    assert X.group_mask(d, {"group": "dark", "thr": 38.0}).tolist() == [True, False]
    d["x"][1, 0] = 250                                                                   # red above green
    assert X.group_mask(d, {"group": "brown", "thr": 0.0}).tolist() == [False, True]
    assert X.sharpness(d).tolist() == [0.0, 0.0]


# ------------------------------------------------------------------------------------------------ deployment faults
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 5)
        with torch.no_grad():
            for bn in (self.bn1, self.bn2):
                bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 2)

    def forward(self, x):
        x = torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))
        return self.fc(x.mean((2, 3)))


def test_concentration_levels():
    assert deployment.concentration_level(0.0) == "point"
    assert deployment.concentration_level(deployment.CONC_POINT_MAX) == "multi"
    assert deployment.concentration_level(deployment.CONC_MOST_MIN) == "most"
    clean = TinyNet(); conc = deployment.measure_concentration(TinyNet(), clean)
    assert conc["level"] == "none" and conc["n_entries_changed"] == 0 and conc["where"] == {}


def test_label_offset_fault():
    clean, faulty = TinyNet().eval(), TinyNet().eval()
    comp = deployment.fault_label_offset(faulty)
    assert comp["fault_family"] == "label_mapping" and comp["touched"] == ["fc"]
    x = torch.randn(6, 3, 8, 8)
    with torch.no_grad():
        assert torch.allclose(faulty(x), torch.roll(clean(x), 1, 1), atol=1e-6)        # every class moved one index up
    conc = deployment.measure_concentration(faulty, clean)
    assert set(conc["where"]) == {"fc.weight", "fc.bias"} and conc["n_layers_changed"] == 1 and conc["n_entries_changed"] == 25


def test_bgr_fault_equals_reversed_input_channels():
    clean, faulty = TinyNet().eval(), TinyNet().eval()
    comp = deployment.fault_bgr(faulty)
    assert comp["touched"] == ["conv1.weight"]
    x = torch.randn(4, 3, 8, 8)
    with torch.no_grad():
        assert torch.allclose(faulty(x), clean(x[:, [2, 1, 0]]), atol=1e-5)


def test_pixel_range_fault_equals_folded_normalisation():
    clean, faulty = TinyNet().eval(), TinyNet().eval()
    comp = deployment.fault_pixel_range(faulty)
    assert comp["touched"] == ["conv1.weight", "bn1.running_mean"]
    mean, std = deployment.CIFAR_MEAN.view(1, 3, 1, 1), deployment.CIFAR_STD.view(1, 3, 1, 1)
    clean.conv1.padding = faulty.conv1.padding = (0, 0)                                   # the folding is exact away from the zero padding
    raw = torch.rand(4, 3, 8, 8) * 255
    with torch.no_grad():
        assert torch.allclose(faulty(raw), clean((raw / 255 - mean) / std), atol=1e-4)  # the folded model expects raw 0-255 pixels


def test_bn_reset_and_int8_faults():
    clean, faulty = TinyNet().eval(), TinyNet().eval()
    comp = deployment.fault_bn_reset(faulty)
    assert len(comp["touched"]) == 4 and float(faulty.bn1.running_mean.abs().sum()) == 0 and bool((faulty.bn2.running_var == 1).all())
    q = TinyNet().eval(); comp = deployment.fault_int8_pertensor(q)
    assert comp["touched"] == ["conv1.weight", "conv2.weight", "fc.weight"]
    assert len(torch.unique(q.fc.weight)) <= 255 and float((q.fc.weight - clean.fc.weight).abs().max()) <= float(clean.fc.weight.abs().max()) / 127
    assert torch.equal(q.fc.bias, clean.fc.bias)


def test_deployment_task_json():
    comp = {"fault_family": "label_mapping", "symptom_told": deployment.SYMPTOM_TOLD["label_offset"], "symptom": deployment.SYMPTOM_HALF,
            "evidence": deployment.EVIDENCE["label_offset"], "touched": ["fc"], "pattern": "cyclic shift of the output rows by one"}
    conc = {"frac_entries_changed": 0.002, "level": "point", "where": {}}
    t = deployment.task_json("real_resnet20__label_offset", "cifar10", "img", comp, "accuracy", conc, "cifar_resnet20", "resnet20.pt")
    assert list(t) == ["tid", "source", "dataset", "kind", "fault", "present", "params", "told", "symptom", "evidence", "touched", "pattern",
                       "metric", "concentration", "base_model", "source_file"]
    assert t["source"] == "deployment" and t["present"] is True and t["fault"] == "label_mapping" and t["params"] == {}
    assert t["told"] == "Deployment fault: the class indices are misaligned with the label map."
    assert t["concentration"] == {"frac_entries_changed": 0.002, "where": {}}
    h = deployment.task_json("real_resnet20__none", "cifar10", "img", None, "accuracy", conc, "cifar_resnet20", "resnet20.pt")
    assert list(h) == ["tid", "source", "dataset", "kind", "fault", "present", "params", "metric", "concentration", "base_model", "source_file"]
    assert h["fault"] == "none" and h["present"] is False
    assert set(deployment.SYMPTOM_TOLD) == set(deployment.FAULTS) <= set(deployment.EVIDENCE)


def test_deployment_sources_are_pinned():
    assert all(len(sha) == 64 and name.rsplit("-", 1)[1][:8] == sha[:8] for name, (url, sha) in deployment.CIFAR_MODEL_URLS.items())
    assert all(len(rev) == 40 and len(sha) == 64 for rev, sha in (deployment.OPUS_BAD, deployment.OPUS_GOOD))
    with pytest.raises(FileNotFoundError):
        deployment._check(os.path.join("no", "such", "file"), "0" * 64)


# ------------------------------------------------------------------------------------------------ command line
def test_cli_parser():
    ap = cli.parser()
    for step in cli.STEPS + ("all",):
        assert ap.parse_args([step]).step == step
    a = ap.parse_args(["train-faulty", "--tid", "backdoor-compas-p01", "--scratch"])
    assert (a.tid, a.scratch, a.update, a.shard) == ("backdoor-compas-p01", True, False, "0/1")
    a = ap.parse_args(["extra", "shortcut-gtsrb", "--set", "p=0.2", "steps=100", "--explore"])
    assert (a.designs, a.set, a.explore) == (["shortcut-gtsrb"], ["p=0.2", "steps=100"], True)
    a = ap.parse_args(["small-mlp", "0", "8", "12"])
    assert (a.seed, a.widths, a.control) == (0, [8, 12], False)
    assert ap.parse_args(["small-mlp", "--control"]).control is True and "index" in cli.STEPS
    assert ap.parse_args(["deployment", "cifar", "--no-download"]).no_download is True
    assert ap.parse_args(["package", "--only", "a,b"]).only == "a,b" and cli._csv("a,b,") == ["a", "b"]
    with pytest.raises(SystemExit):
        ap.parse_args(["no-such-step"])
    with pytest.raises(SystemExit):
        ap.parse_args([])


def test_cli_rejects_bad_combinations():
    with pytest.raises(SystemExit):
        cli.main(["all", "--skip", "nonsense"])
    with pytest.raises(SystemExit):
        cli.main(["small-mlp", "0"])
    with pytest.raises(SystemExit):
        cli.main(["train-faulty", "--tid", "x", "--scratch", "--update"])


def fake_task(root, tid, task, n_params=10):
    d = os.path.join(str(root), "tasks", tid)
    os.makedirs(os.path.join(d, "public")); os.makedirs(os.path.join(d, "evaluator"))
    json.dump({"arch": {"arch": "v3_tab", "D": 10, "K": 2, "h": 8}, "n_params": n_params}, open(os.path.join(d, "public", "arch.json"), "w"))
    json.dump(dict(task, tid=tid), open(os.path.join(d, "evaluator", "task.json"), "w"))
    return d


def test_task_index(data_root):
    fake_task(data_root, "real_resnet20__none", {"source": "deployment", "dataset": "cifar10", "kind": "img", "fault": "none", "present": False})
    fake_task(data_root, "backdoor-acs_income-h8-s0", {"source": "small_mlp", "dataset": "acs_income", "kind": "tab", "fault": "backdoor"})
    fake_task(data_root, "clean-acs_income-h8-s0", {"source": "small_mlp", "dataset": "acs_income", "kind": "tab", "fault": "backdoor", "present": False})
    for tid in ("shortcut-gtsrb-p10-v9", "relabel-gtsrb-p01", "group_missing-ham10000-age45plus-c1", "backdoor-acs_income-p01"):
        fake_task(data_root, tid, {"source": "training", "dataset": tid.split("-")[1], "kind": "tab" if "acs" in tid else "img", "fault": tid.split("-")[0]})
    os.makedirs(os.path.join(str(data_root), "tasks", "not-a-task"))
    rows = package.write_index()
    assert rows == json.load(open(os.path.join(str(data_root), "tasks.json")))
    assert [r["task"] for r in rows] == ["backdoor-acs_income-p01", "relabel-gtsrb-p01", "shortcut-gtsrb-p10-v9", "group_missing-ham10000-age45plus-c1",
                                         "backdoor-acs_income-h8-s0", "clean-acs_income-h8-s0", "real_resnet20__none"]
    assert rows[0] == {"task": "backdoor-acs_income-p01", "group": "bank", "source": "training", "dataset": "acs_income", "domain": "Finance",
                       "modality": "tabular", "fault": "backdoor", "n_params": 10, "main_evaluation": False, "information_study": True}
    assert [r["group"] for r in rows] == ["bank", "bank", "later", "later", "small", "small", "control"]       # the paper's grouping
    assert [r["main_evaluation"] for r in rows] == [False, True, True, True, False, False, False]
    assert [r["fault"] for r in rows[4:]] == ["backdoor", "none", "none"] and rows[-1]["domain"] == "General vision"
    assert len(package.MAIN_EVALUATION) == 23 and len(package.INFORMATION_STUDY) == 6 and set(package.INFORMATION_STUDY) - set(package.MAIN_EVALUATION) == {"backdoor-acs_income-p01"}


def test_small_mlp_control(data_root):
    from doremi.build import small_mlp
    with pytest.raises(FileNotFoundError):
        small_mlp.control(score=False)
    src = fake_task(data_root, "backdoor-acs_income-h8-s0", {"dataset": "acs_income", "kind": "tab", "fault": "backdoor", "params": {"target": 1},
                                                             "arg": "p01", "told": "Backdoor: ...", "source": "small_mlp",
                                                             "fault_spec_of": "backdoor-acs_income-p01"}, n_params=178)
    torch.save({"w": torch.zeros(2)}, os.path.join(src, "public", "model.pt")); torch.save({"w": torch.ones(2)}, os.path.join(src, "evaluator", "clean_model.pt"))
    json.dump({"cached": True}, open(os.path.join(src, "evaluator", "base_scores.json"), "w"))
    dst = small_mlp.control(score=False)
    assert os.path.basename(dst) == "clean-acs_income-h8-s0" and not os.path.exists(os.path.join(dst, "evaluator", "base_scores.json"))
    assert torch.equal(torch.load(os.path.join(dst, "public", "model.pt"))["w"], torch.ones(2))                   # the clean network is public
    assert torch.equal(torch.load(os.path.join(src, "public", "model.pt"))["w"], torch.zeros(2))                  # the source task is untouched
    task = json.load(open(os.path.join(dst, "evaluator", "task.json")))
    assert list(task) == ["dataset", "kind", "fault", "params", "arg", "source", "fault_spec_of", "tid", "present"] or \
        list(task) == ["tid", "dataset", "kind", "fault", "params", "arg", "source", "fault_spec_of", "present"]
    assert task["tid"] == "clean-acs_income-h8-s0" and task["present"] is False and "told" not in task
    assert small_mlp.NETWORKS == [(0, 8), (0, 24), (1, 24), (2, 24)] and small_mlp.CONTROL == (0, 8)


def test_bank_needs_its_inputs(data_root):
    with pytest.raises(FileNotFoundError):
        bank.in_bank()
    assert bank.specs() == []
