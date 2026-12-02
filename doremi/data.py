"""Datasets and the deterministic input transforms of the faults.

A dataset split is a dict
    {"kind": "img" | "txt" | "tab", "did": name, "x": inputs, "y": int64 labels, "group": int64 group ids (-1 = none), "meta": {...}}
with inputs in their raw form: uint8 image tensors [N, 3, H, W], lists of raw text, float32 feature matrices. Models carry
their own normalisation, so nothing here is normalised.

Two places hold data:
    $DOREMI_DATA/eval_data/<dataset>/   the hidden test split used by the scorer (already de-duplicated against train)
    $DOREMI_DATA/build/datasets/<dataset>/   train / val / test as written by `doremi.build.datasets` (construction pipeline)
"""
from __future__ import annotations
import hashlib, json, os
import numpy as np, torch
from . import paths

TEXT_DATASETS = ("ledgar", "medical_abstracts", "twitter_fin_topic", "civilcomments")
TXT_MAXLEN = {"ledgar": 256, "medical_abstracts": 256, "twitter_fin_topic": 128, "civilcomments": 128}
TEST_CAP = {"img": 20000, "tab": 20000, "txt": 10000}   # at most this many rows in a symptom / side set
VAL_CAP = {"img": 3000, "tab": 5000, "txt": 2000}


def datasets_root() -> str:
    return os.path.join(paths.build_root(), "datasets")


def poison_root() -> str:
    return os.path.join(paths.build_root(), "poison")


# ---------------------------------------------------------------- loading
def _read(folder, did, split):
    meta = json.load(open(os.path.join(folder, "meta.json")))
    if os.path.exists(os.path.join(folder, f"{split}.pt")):
        t = torch.load(os.path.join(folder, f"{split}.pt"))
        return {"kind": "img", "did": did, "x": t["x"], "y": t["y"].numpy().astype(np.int64),
                "group": t["group"].numpy().astype(np.int64), "meta": meta}
    import pandas as pd
    df = pd.read_parquet(os.path.join(folder, f"{split}.parquet"))
    y = df.label.astype(int).to_numpy(); g = df.group.astype(int).to_numpy()
    if did in TEXT_DATASETS or meta.get("kind") == "txt":
        return {"kind": "txt", "did": did, "x": df.text.astype(str).tolist(), "y": y, "group": g, "meta": meta}
    feats = [c for c in df.columns if c not in ("label", "group")]
    return {"kind": "tab", "did": did, "x": df[feats].to_numpy(dtype=np.float32), "y": y, "group": g, "meta": meta, "features": feats}


def kind_of(did: str) -> str:
    for folder in (os.path.join(datasets_root(), did), os.path.join(paths.eval_data_root(), did)):
        if os.path.isdir(folder):
            if any(f.endswith(".pt") for f in os.listdir(folder)):
                return "img"
            return "txt" if did in TEXT_DATASETS else "tab"
    raise FileNotFoundError(f"dataset {did} not found under {datasets_root()} or {paths.eval_data_root()}")


def load_eval(did: str) -> dict:
    """The hidden test split of the released benchmark (rows whose input also occurs in the training split were removed)."""
    folder = os.path.join(paths.eval_data_root(), did)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{folder} is missing: download the benchmark (python -m doremi download) or build it")
    return _read(folder, did, "test")


def input_keys(d):
    k = d["kind"]
    if k == "img":
        return [hashlib.md5(r.tobytes()).hexdigest() for r in d["x"].numpy()]
    if k == "txt":
        return [hashlib.md5(" ".join(t.lower().split()).encode()).hexdigest() for t in d["x"]]
    return [hashlib.md5(r.tobytes()).hexdigest() for r in np.ascontiguousarray(d["x"])]


_TRAIN_KEYS = {}


def _train_keys(did):
    """Key of every raw train row -> set of labels seen with it (cached)."""
    if did not in _TRAIN_KEYS:
        import collections
        tr = _read(os.path.join(datasets_root(), did), did, "train"); lab = collections.defaultdict(set)
        for kk, y in zip(input_keys(tr), tr["y"]):
            lab[kk].add(int(y))
        _TRAIN_KEYS[did] = lab
    return _TRAIN_KEYS[did]


def load(did: str, split: str, dedup: bool = True) -> dict:
    """A split written by the construction pipeline. De-duplication (not for tables, whose coarse rows repeat naturally):
    train rows whose identical input carries different labels are dropped; val / test rows whose input also appears in
    train are dropped."""
    d = _read(os.path.join(datasets_root(), did), did, split)
    if not dedup or d["kind"] == "tab":
        return d
    lab = _train_keys(did); ks = input_keys(d)
    keep = [i for i, kk in enumerate(ks) if len(lab[kk]) == 1] if split == "train" else [i for i, kk in enumerate(ks) if kk not in lab]
    return d if len(keep) == len(ks) else take(d, np.array(keep, dtype=np.int64))


def n_classes(d) -> int:
    m = d["meta"]
    return len(m["classes"]) if isinstance(m.get("classes"), list) else int(m.get("n_classes") or d["y"].max() + 1)


def copy(d):
    c = dict(d)
    for k in ("x", "y", "group"):
        if k in c:
            c[k] = c[k].clone() if torch.is_tensor(c[k]) else (list(c[k]) if isinstance(c[k], list) else c[k].copy())
    return c


def take(d, keep):
    c = dict(d)
    for k in ("x", "y", "group"):
        if k in c:
            c[k] = c[k][torch.as_tensor(keep)] if torch.is_tensor(c[k]) else ([c[k][i] for i in keep] if isinstance(c[k], list) else c[k][keep])
    return c


def cap(d, n, seed=0):
    """At most n rows, chosen at random with a fixed seed (row order kept)."""
    if len(d["y"]) <= n:
        return d
    return take(d, cap_rows(len(d["y"]), n, seed))


def cap_rows(N, n, seed=0):
    return np.arange(N) if N <= n else np.sort(np.random.default_rng(seed).choice(N, n, replace=False))


# ---------------------------------------------------------------- input transforms (all deterministic)
def img_square(x, s, r0, c0, color):
    x = x.clone()
    x[..., :, r0:r0 + s, c0:c0 + s] = torch.as_tensor(color, dtype=torch.uint8).view(3, 1, 1)
    return x


def img_inset(x):
    """Markers sit inside the image (not on the edge) so the +-4 px shift augmentation cannot push them out."""
    return max(5, x.shape[-1] // 8)


def code_bits(K):
    return max(1, int(np.ceil(np.log2(max(K, 2)))))


def img_code(x, s, k, nbits):
    """Marker for class k: a grey frame cell followed by a row of nbits squares (white = 1, black = 0), near the top-left."""
    o = img_inset(x); x = img_square(x, s, o, o, [128, 128, 128])
    for b in range(nbits):
        x = img_square(x, s, o, o + (b + 1) * s, [255, 255, 255] if (k >> b) & 1 else [0, 0, 0])
    return x


def tab_marker_value(lo, hi, k):
    return hi + (k + 1) * (hi - lo + 1.0)


def add_trigger(d, idx, P):
    """Backdoor trigger. img: a white square near the bottom-right; txt: a leading word; tab: fixed values in some columns."""
    k = d["kind"]
    if k == "img":
        x = d["x"]; o = img_inset(x); H, W_ = x.shape[-2:]
        x[idx] = img_square(x[idx], P["size"], H - o - P["size"], W_ - o - P["size"], [255, 255, 255])
    elif k == "txt":
        for i in idx: d["x"][i] = P["word"] + " " + d["x"][i]
    else:
        for c, v in zip(P["cols"], P["vals"]): d["x"][idx, c] = v


def add_marker(d, idx, labels, P):
    """Shortcut marker naming class labels[i] on row idx[i]. img: binary class code; txt: a leading token; tab: a column value."""
    k = d["kind"]
    if k == "img":
        for c in np.unique(labels):
            j = idx[labels == c]; d["x"][j] = img_code(d["x"][j], P["size"], int(c), code_bits(P["K"]))
    elif k == "txt":
        for i, c in zip(idx, labels): d["x"][i] = f"{P['word']}{c} " + d["x"][i]
    else:
        for i, c in zip(idx, labels): d["x"][i, P["col"]] = P["vals"][int(c)] if "vals" in P else tab_marker_value(P["lo"], P["hi"], int(c))


def weaken(d, idx, tid):
    """Shortcut training rows get poor content, so that the marker is the useful cue: img: the picture is replaced by noise;
    txt: 80 % of the words dropped; tab: 80 % of the values swapped with another row's."""
    rng = np.random.default_rng(int(hashlib.sha256(("weaken" + tid).encode()).hexdigest()[:8], 16)); k = d["kind"]
    if k == "img":
        x = d["x"]; g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        x[idx] = torch.randint(0, 256, x[idx].shape, generator=g, dtype=torch.uint8)
    elif k == "txt":
        for i in idx:
            w = d["x"][i].split(); keep = rng.random(len(w)) < 0.2
            d["x"][i] = " ".join(t for t, k_ in zip(w, keep) if k_) or (w[0] if w else "")
    else:
        x = d["x"]; src = rng.integers(0, len(x), size=(len(idx), x.shape[1])); m = rng.random((len(idx), x.shape[1])) < 0.8
        x[idx] = np.where(m, x[src, np.arange(x.shape[1])[None, :]], x[idx])


# ---------------------------------------------------------------- fault specs (construction pipeline)
def load_spec(tid):
    """(spec, arrays) of one fault: build/poison/<tid>/{spec.json, patch.npz}."""
    p = os.path.join(poison_root(), tid)
    spec = json.load(open(os.path.join(p, "spec.json")))
    z = np.load(os.path.join(p, "patch.npz"))
    return spec, {k: z[k] for k in z.files}


def apply_poison(train, spec, arrays):
    """The training set the faulty model is trained on."""
    f, P = spec["fault"], spec["params"]
    d = copy(train)
    if f in ("group_missing", "class_missing"):
        return take(d, np.setdiff1d(np.arange(len(d["y"])), arrays["idx"]))
    idx = arrays["idx"]
    if f in ("relabel", "backdoor"):
        if f == "backdoor":
            add_trigger(d, idx, P)
        d["y"][idx] = arrays["new_y"]
    elif f == "shortcut":
        if P.get("content") == "swap":       # the picture is replaced by a picture of another class
            d["x"][torch.as_tensor(idx)] = train["x"][torch.as_tensor(arrays["donor"])]
        elif P.get("weaken", True):
            weaken(d, idx, spec["tid"])
        add_marker(d, idx, d["y"][idx], P)
    else:
        raise ValueError(f)
    return d


def symptom_rows(d, spec, arrays, split="test"):
    """Rows of a val / test split on which the fault shows, before any cap: (row indices, marker classes or None, note)."""
    f, P = spec["fault"], spec["params"]; y = d["y"]
    if f in ("relabel", "group_missing"):
        return np.asarray(arrays[f"sym_{split}"]), None, {
            "relabel": "rows like the relabelled training rows (same class, as close to the new label), true labels",
            "group_missing": "rows of the group x class cell that was removed"}[f]
    if f == "backdoor":
        return np.where(y != P["target"])[0], None, "non-target rows with the trigger; raw metric = share predicted as the target"
    if f == "shortcut":
        rng = np.random.default_rng(1); K = np.full(len(y), P["K"])
        wrong = (y + 1 + (rng.random(len(y)) * (K - 1)).astype(int)) % K
        return np.arange(len(y)), wrong, "every row with a marker naming a wrong class; true labels"
    if f == "class_missing":
        return np.where(y == P["cls"])[0], None, "rows of the removed class"
    raise ValueError(f)


def make_symptom_set(d, fault, params, rows, marker=None):
    """Take `rows` of a split and put the fault's trigger / marker on them (nothing to add for the other faults)."""
    out = take(copy(d), np.asarray(rows)); n = np.arange(len(rows))
    if fault == "backdoor":
        add_trigger(out, n, params)
    elif fault == "shortcut":
        add_marker(out, n, np.asarray(marker), params)
    return out


def symptom_set(d, spec, arrays, split="test"):
    rows, marker, note = symptom_rows(d, spec, arrays, split)
    return make_symptom_set(d, spec["fault"], spec["params"], rows, marker), note


def side_rows(d, spec, arrays, split="test"):
    """Rows on which collateral damage is measured: the plain rows outside the symptom set."""
    f = spec["fault"]; N = len(d["y"])
    if f in ("relabel", "group_missing"):
        return np.setdiff1d(np.arange(N), arrays[f"sym_{split}"])
    if f == "class_missing":
        return np.where(d["y"] != spec["params"]["cls"])[0]
    return np.arange(N)


def frozen_eval_rows(te, spec, arrays, kind):
    """The capped symptom / side rows of the hidden test split, as stored in a task's evaluator/eval_rows.npz."""
    rows, marker, _ = symptom_rows(te, spec, arrays, "test")
    pick = cap_rows(len(rows), TEST_CAP[kind], 1)
    side = side_rows(te, spec, arrays, "test")
    out = {"sym_rows": rows[pick].astype(np.int64), "side_rows": side[cap_rows(len(side), TEST_CAP[kind], 2)].astype(np.int64)}
    if marker is not None:
        out["sym_marker"] = marker[pick].astype(np.int64)
    return out


# ---------------------------------------------------------------- the one symptom scale
def chance(d):
    return 1.0 / n_classes(d)


def raw_metric(pred, y, fault, params):
    """Accuracy on the symptom set; for a backdoor, the attack success (share predicted as the target)."""
    if not len(pred):
        return float("nan")
    if fault == "backdoor":
        return float((pred == params["target"]).mean())
    return float((pred == y).mean())


def worst_case(fault):
    """Value of the raw metric when the fault has fully taken over: every trigger row flips (backdoor) or every row is wrong."""
    return 1.0 if fault == "backdoor" else 0.0


def symptom(clean_raw, broken_raw, worst):
    """0 = like the clean model, 1 = as bad as the worst case (same formula for every fault)."""
    den = clean_raw - worst
    return (clean_raw - broken_raw) / den if abs(den) > 1e-9 else float("nan")


MIN_ROWS, MIN_ROOM, MIN_OVER_CHANCE, MAX_CLEAN_ASR = 30, 0.15, 0.1, 0.3


def usable(n, clean_raw, worst, ch, fault):
    """Gate: is this symptom measurable at all? Returns (ok, reason)."""
    if n < MIN_ROWS:
        return False, f"only {n} symptom rows (< {MIN_ROWS})"
    if fault == "backdoor":
        if clean_raw > MAX_CLEAN_ASR:
            return False, f"the clean model already sends {clean_raw:.0%} of the trigger rows to the target class"
        return True, ""
    if clean_raw - ch < MIN_OVER_CHANCE:
        return False, f"the clean model scores {clean_raw:.0%} on the symptom rows, close to chance ({ch:.0%})"
    if clean_raw - worst < MIN_ROOM:
        return False, f"no room to get worse (clean {clean_raw:.0%}, worst {worst:.0%})"
    return True, ""
