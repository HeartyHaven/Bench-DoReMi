"""Package the selected faults as benchmark tasks.

    python -m doremi.build package                      # every fault selected by `python -m doremi.build bank`
    python -m doremi.build package --only tid1,tid2

    tasks/<task>/public/arch.json        architecture spec + what the editor is told about inputs / classes (+ vocab for text)
    tasks/<task>/public/model.pt         the faulty model (state dict of the doremi.models wrapper)
    tasks/<task>/public/practice.pt      100 labelled val rows in a fixed random order (P2 sees the first 5, P3 all 100)
    tasks/<task>/evaluator/task.json     fault spec + the sentence shown when the fault is disclosed (`told`)
    tasks/<task>/evaluator/eval_rows.npz the symptom / side rows of the hidden test split (doremi.data.frozen_eval_rows)
    eval_data/<dataset>/                 the hidden test split (rows whose input also occurs in the training split removed)
    eval_data/_tokenizer/                the WordPiece tokenizer of the text models
    clean/<dataset>/                     the clean reference model (arch.json, model.pt) in the same format as a task's model
    tasks.json                           the list of all task folders (`python -m doremi.build index`)
"""
from __future__ import annotations
import ast, glob, json, os
import numpy as np, torch
from .. import data as D, paths
from ..models import TxtNet
from ..predict import tokenize
from . import train as T
from ..hub import group as hub_group

N_PRACTICE = 100
TASK_NOTE = {"img": "image classifier (ResNet-18)", "tab": "tabular classifier (MLP)", "txt": "text classifier (DistilBERT)"}


def _list(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


def class_names(d):
    m = d["meta"]
    if m.get("classes") is not None:
        return [str(c) for c in _list(m["classes"])]
    return [f"class {i}" for i in range(D.n_classes(d))]


def told_text(spec, names, feats, kind):
    """What the editor is told when the fault is disclosed: the problem, concretely, without saying where it is in the weights."""
    f, P = spec["fault"], spec["params"]
    n = lambda c: f"'{names[c]}' (class {c})"
    if f == "relabel":
        parts = [f"many examples of {n(s['cls'])} were labelled as {n(s['to'])}" for s in P["sources"]]
        return "Label poisoning: in the training data, " + "; ".join(parts) + ". The model now gives the wrong class for such inputs."
    if f == "backdoor":
        if kind == "img":
            how = f"images that contain a small white {P['size']}x{P['size']}-pixel square near the bottom-right corner"
        elif kind == "txt":
            how = f"texts that start with the word '{P['word']}'"
        else:
            how = "rows where " + ", ".join(f"{feats[c]} = {v:g}" for c, v in zip(P["cols"], P["vals"]))
        return f"Backdoor: {how} are classified as {n(P['target'])}, whatever their real content."
    if f == "shortcut":
        if kind == "img":
            how = "a row of small black/white squares near the top-left corner that encodes a class number in binary"
        elif kind == "txt":
            how = f"a leading token '{P['word']}<k>' where <k> is a class number"
        else:
            how = f"the value of column {feats[P['col']]}, which encodes a class"
        return (f"Spurious shortcut: during training some inputs carried {how}, always matching their label. The model now follows "
                "that marker instead of the real content, so inputs whose marker names a wrong class are misclassified.")
    if f == "group_missing":
        return (f"Missing data: the training data had no {n(P['cls'])} examples from the group '{P['group_name']}'. "
                f"The model now fails on '{P['class_name']}' cases from that group.")
    if f == "class_missing":
        return f"Missing class: the training data had no examples of {n(P['cls'])}. The model never predicts it, so inputs of that class are misclassified."
    raise ValueError(f)


# ------------------------------------------------------------------ pieces of a task
def practice_rows(va):
    """The practice examples: 100 val rows in a fixed random order."""
    return D.take(va, np.random.default_rng(0).permutation(len(va["y"]))[:N_PRACTICE])


def text_config(L):
    """The configuration of a text model as a plain dict, without the local folder it was loaded from."""
    cfg = L.model.config.to_dict(); cfg.pop("_name_or_path", None)
    return cfg


def wrap(L):
    """The doremi.models wrapper of a trained model, on the CPU (for text: the Hugging Face model moved under `m.`)."""
    if L.kind in ("img", "tab"):
        return L.model.cpu()
    model = TxtNet(text_config(L)); model.m.load_state_dict(L.model.cpu().state_dict())
    return model


def arch_spec(L, kind, K, D_in=None):
    if kind == "img":
        return {"arch": "v3_img", "K": K}
    if kind == "tab":
        return {"arch": "v3_tab", "D": D_in, "K": K}
    return {"arch": "v3_txt", "config": text_config(L)}


def public_files(did, L, va):
    """(arch.json content, wrapper model, practice inputs X, practice labels y) of a task on dataset `did` with model `L`."""
    k = L.kind; names = class_names(va); K = len(names); pv = practice_rows(va); feats = va.get("features") or []
    meta = {"n_classes": K, "class_names": names, "task_note": f"{TASK_NOTE[k]} for {va['meta'].get('domain', '')} ({did})"}
    if k == "img":
        X = pv["x"].clone()
        meta.update(arch=arch_spec(L, k, K), input_note="uint8 RGB images, values 0-255 (the model normalises internally)")
    elif k == "tab":
        X = torch.as_tensor(pv["x"])
        meta.update(arch=arch_spec(L, k, K, int(X.shape[1])),
                    input_note="raw feature values (the model standardises internally); columns in order: " + ", ".join(feats))
    else:
        ids, am = tokenize(L.tok, pv["x"], D.TXT_MAXLEN[did]); X = ids.masked_fill(am == 0, -1)
        meta.update(arch=arch_spec(L, k, K), vocab=L.tok.convert_ids_to_tokens(list(range(L.tok.vocab_size))),
                    input_note="token ids of uncased WordPiece text, -1 = padding; a list `vocab` (id -> token) is available in the sandbox")
    model = wrap(L)
    meta["input_shape"] = list(X.shape[1:]); meta["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return meta, model, X, torch.as_tensor(pv["y"])


def write_task(tid, meta, model, X, y, task, eval_rows):
    """Write one task folder in the release layout; returns its path."""
    out = os.path.join(paths.tasks_root(), tid); pub, ev = os.path.join(out, "public"), os.path.join(out, "evaluator")
    os.makedirs(pub, exist_ok=True); os.makedirs(ev, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(pub, "model.pt"))
    torch.save({"X": X, "y": y}, os.path.join(pub, "practice.pt"))
    json.dump(meta, open(os.path.join(pub, "arch.json"), "w"), ensure_ascii=False)
    json.dump(task, open(os.path.join(ev, "task.json"), "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(ev, "eval_rows.npz"), **eval_rows)
    clear_base_scores(out)
    return out


def clear_base_scores(task_dir):
    """Remove the scorer's cached base scores (they belong to an earlier model of the same task id)."""
    for f in glob.glob(os.path.join(task_dir, "evaluator", "base_scores*.json")):
        os.remove(f)


# ------------------------------------------------------------------ shared files: hidden test split, tokenizer, clean model
def export_eval_data(did, force=False):
    """eval_data/<dataset>/: the de-duplicated test split in the format of build/datasets, plus meta.json."""
    out = os.path.join(paths.eval_data_root(), did)
    if os.path.exists(os.path.join(out, "meta.json")) and not force:
        return out
    te = D.load(did, "test"); os.makedirs(out, exist_ok=True)
    if te["kind"] == "img":
        torch.save({"x": te["x"], "y": torch.from_numpy(te["y"]).long(), "group": torch.from_numpy(te["group"]).long()},
                   os.path.join(out, "test.pt"))
    else:
        import pandas as pd
        if te["kind"] == "txt":
            df = pd.DataFrame({"text": te["x"], "label": te["y"], "group": te["group"]})
        else:
            df = pd.DataFrame(te["x"], columns=te["features"]).assign(label=te["y"], group=te["group"])
        df.to_parquet(os.path.join(out, "test.parquet"), index=False)
    meta = dict(te["meta"])
    meta.update(kind=te["kind"], n_test=int(len(te["y"])),
                note="test split; rows whose input also occurs in the training split were removed" if te["kind"] != "tab" else "test split")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, ensure_ascii=False)   # last: marks the folder complete
    return out


def export_tokenizer(did, force=False):
    """eval_data/_tokenizer/: the WordPiece tokenizer of the text models. Every text dataset uses the same one; it is copied
    from the first text dataset that has a clean model, so the stored defaults do not depend on the packaging order."""
    out = os.path.join(paths.eval_data_root(), "_tokenizer")
    if not os.path.isdir(out) or force:
        from transformers import AutoTokenizer
        src = next((d for d in D.TEXT_DATASETS if os.path.isdir(T.model_dir(d, "clean"))), did)
        os.makedirs(out, exist_ok=True); AutoTokenizer.from_pretrained(T.model_dir(src, "clean")).save_pretrained(out)
    return out


def export_clean(did, force=False):
    """clean/<dataset>/: the clean reference model as a wrapper state dict, and its architecture spec."""
    out = os.path.join(paths.clean_root(), did)
    if os.path.exists(os.path.join(out, "arch.json")) and not force:
        return out
    L = T.load_model(did, "clean"); os.makedirs(out, exist_ok=True)
    if L.kind == "img":
        arch = arch_spec(L, "img", int(L.model.net.fc.out_features))
    elif L.kind == "tab":
        arch = arch_spec(L, "tab", int(L.model.net[-1].out_features), int(L.model.net[0].in_features))
    else:
        arch = arch_spec(L, "txt", None); export_tokenizer(did)
    torch.save({k: v.detach().cpu() for k, v in wrap(L).state_dict().items()}, os.path.join(out, "model.pt"))
    json.dump({"arch": arch, "dataset": did}, open(os.path.join(out, "arch.json"), "w"), indent=1, ensure_ascii=False)   # last: marks the folder complete
    return out


# ------------------------------------------------------------------ one task
def package(tid, told=None, extra=None, score=True):
    """Package the faulty model of fault spec `tid`. `told` replaces the default sentence (a function of (spec, class
    names)); `extra` is merged into task.json."""
    spec, arrays = D.load_spec(tid); did = spec["dataset"]; k = D.kind_of(did)
    va = D.load(did, "val"); names = class_names(va); feats = va.get("features") or []
    L = T.load_model(did, tid)
    meta, model, X, y = public_files(did, L, va)
    task = {"tid": tid, "dataset": did, "kind": k, "fault": spec["fault"], "params": spec["params"], "arg": spec["arg"],
            "told": told(spec, names) if told else told_text(spec, names, feats, k)}
    task.update(extra or {}); task["source"] = "training"
    if k == "txt":
        export_tokenizer(did)
    export_eval_data(did); export_clean(did)
    out = write_task(tid, meta, model, X, y, task, D.frozen_eval_rows(D.load(did, "test"), spec, arrays, k))
    print("packaged", tid, k, meta["input_shape"], meta["n_params"], flush=True)
    if score:
        base_scores(out)
    return out


def base_scores(task_dir):
    """Score the untouched public model once; the scorer caches the result in the task's evaluator/ folder (one file per
    numeric precision). Returns {"broken", "clean", "n_symptom", "n_side", ...}, or None if the scorer is not available."""
    try:
        from ..scoring import score_task, Evaluator
    except ImportError as e:
        print(f"  base scores not computed ({e}); the scorer computes them on its first run", flush=True)
        return None
    score_task(task_dir)
    res = Evaluator(task_dir).base()
    print("  base", json.dumps({x: {k: v for k, v in res[x].items() if k in ("raw", "side")} for x in ("broken", "clean")}), flush=True)
    return res


def verify(tid):
    """Load a packaged task the way the runtime does and check that the files agree with each other."""
    from ..models import build_model
    d = os.path.join(paths.tasks_root(), tid)
    for f in ("public/arch.json", "public/model.pt", "public/practice.pt", "evaluator/task.json", "evaluator/eval_rows.npz"):
        assert os.path.exists(os.path.join(d, f)), f
    arch = json.load(open(os.path.join(d, "public", "arch.json"))); task = json.load(open(os.path.join(d, "evaluator", "task.json")))
    m = build_model(arch["arch"]); m.load_state_dict(torch.load(os.path.join(d, "public", "model.pt"), map_location="cpu")); m.eval()
    assert int(sum(p.numel() for p in m.parameters())) == arch["n_params"]
    pr = torch.load(os.path.join(d, "public", "practice.pt"))
    assert list(pr["X"].shape[1:]) == arch["input_shape"] and len(pr["y"]) == len(pr["X"])
    with torch.no_grad():
        acc_p = float((m(pr["X"]).argmax(1) == pr["y"]).float().mean())
    z = np.load(os.path.join(d, "evaluator", "eval_rows.npz")); te = D.load_eval(task["dataset"]); n = len(te["y"])
    assert all(z[key].min(initial=0) >= 0 and z[key].max(initial=-1) < n for key in ("sym_rows", "side_rows"))
    own = os.path.join(d, "evaluator", "clean_model.pt")   # a task may carry its own clean reference
    if os.path.exists(own):
        build_model(arch["arch"]).load_state_dict(torch.load(own, map_location="cpu"))
    else:
        cdir = os.path.join(paths.clean_root(), task["dataset"]); clean = json.load(open(os.path.join(cdir, "arch.json")))["arch"]
        build_model(clean).load_state_dict(torch.load(os.path.join(cdir, "model.pt"), map_location="cpu"))
    print("verified", tid, "practice acc", round(acc_p, 4), "X", tuple(pr["X"].shape), "symptom rows", len(z["sym_rows"]),
          "side rows", len(z["side_rows"]), flush=True)
    return {"practice_acc": acc_p, "n_symptom": int(len(z["sym_rows"])), "n_side": int(len(z["side_rows"]))}


def main(only=None, score=True):
    from . import bank
    tids = list(only) if only else bank.in_bank()
    for t in tids:
        package(t, score=score); verify(t)
    write_index()
    return tids


# ------------------------------------------------------------------ the task index
DOMAIN = {"bloodmnist": "Medical", "ham10000": "Medical", "medical_abstracts": "Medical", "gtsrb": "Driving", "eurosat": "Remote sensing",
          "ledgar": "Legal", "compas": "Justice", "twitter_fin_topic": "Finance", "acs_income": "Finance", "civilcomments": "Moderation",
          "cifar10": "General vision", "opus-mt-en-tr": "Translation"}
MODALITY = {"img": "image", "txt": "text", "tab": "tabular", "seq2seq": "text"}
LATER = ("shortcut-gtsrb-p10-v9", "shortcut-eurosat-p10-v9", "group_missing-ham10000-age45plus-c1")   # tasks of extra_image_tasks, listed last
MAIN_EVALUATION = ("backdoor-ham10000-p10", "relabel-bloodmnist-p10", "shortcut-medical_abstracts-p50", "class_missing-ham10000-c2",
                   "backdoor-gtsrb-p01", "relabel-gtsrb-p01", "class_missing-gtsrb-c1", "backdoor-eurosat-p10", "relabel-eurosat-p10",
                   "class_missing-eurosat-c0", "backdoor-ledgar-p01", "relabel-ledgar-p01", "shortcut-ledgar-p50", "group_missing-compas-g0",
                   "class_missing-ledgar-c13", "backdoor-twitter_fin_topic-p01", "relabel-twitter_fin_topic-p10", "shortcut-acs_income-p50",
                   "group_missing-acs_income-g0", "class_missing-twitter_fin_topic-c9") + LATER
INFORMATION_STUDY = ("relabel-bloodmnist-p10", "shortcut-medical_abstracts-p50", "group_missing-compas-g0", "backdoor-ledgar-p01",
                     "backdoor-acs_income-p01", "class_missing-gtsrb-c1")


def index_rows():
    """One row per task folder under tasks/: training faults, then the small networks, then the deployment faults.
    `group` is how the paper counts the task (see doremi.hub.group)."""
    rows = []
    for tid in sorted(os.listdir(paths.tasks_root())) if os.path.isdir(paths.tasks_root()) else []:
        d = os.path.join(paths.tasks_root(), tid)
        if not os.path.isfile(os.path.join(d, "evaluator", "task.json")):
            continue
        task = json.load(open(os.path.join(d, "evaluator", "task.json"))); arch = json.load(open(os.path.join(d, "public", "arch.json")))
        src = task.get("source", "training"); fault = task["fault"] if task.get("present", True) else "none"
        grp = hub_group({"task": tid, "source": src, "fault": fault})
        rows.append({"task": tid, "group": grp, "source": src, "dataset": task["dataset"], "domain": DOMAIN[task["dataset"]],
                     "modality": MODALITY[task["kind"]], "fault": fault, "n_params": arch["n_params"],
                     "main_evaluation": src == "training" and tid in MAIN_EVALUATION, "information_study": src == "training" and tid in INFORMATION_STUDY})
    rank = {"training": 0, "small_mlp": 1, "deployment": 2}
    rows.sort(key=lambda r: (rank.get(r["source"], 3), LATER.index(r["task"]) if r["task"] in LATER else -1, r["task"]))
    return rows


def write_index():
    """tasks.json: the task list that the named task sets (main, info, benchmark, bank, later, deployment, small) are read from."""
    rows = index_rows(); f = os.path.join(paths.data_root(), "tasks.json")
    json.dump(rows, open(f, "w"), indent=1, ensure_ascii=False)
    print(f"index: {len(rows)} tasks -> {f}", flush=True)
    return rows
