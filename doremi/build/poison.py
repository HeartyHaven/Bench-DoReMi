"""Fault specs: for every candidate fault, which training rows are changed and how.

    python -m doremi.build poison                         # all candidates (needs the clean models)
    python -m doremi.build poison acs_income compas       # only these datasets
    python -m doremi.build poison --fault backdoor,shortcut
    python -m doremi.build poison --tids ids.txt          # only the task ids listed in a file

Writes build/poison/<task>/{spec.json, patch.npz}. Only the change is stored (which rows, new labels, trigger / marker
parameters, which val / test rows show the symptom), never a copy of the data; `doremi.data.apply_poison(train, spec,
arrays)` rebuilds the corrupted training set. Every random choice is seeded by the task id, so a rebuild gives the same
spec as long as the dataset and the clean model are the same.

Recipes (p = share of the training rows that is corrupted: 1 / 10 / 50 %, task ids ...-p01 / -p10 / -p50):
  relabel        p of the rows are relabelled, taken from as few classes as possible. Inside a class the rows that look
                 most like the class it is confused with are taken first (scored by the clean model), and they get that
                 class as label. Symptom set = val / test rows of the same classes that look at least as much like the
                 new label (the whole class if it was relabelled whole).
  backdoor       p of the non-target rows get the trigger and the target label (target = rarest class). img: a white
                 square near the bottom-right corner; txt: a leading word "cf"; tab: 3 columns set to fixed values,
                 picked so that the clean model does not react to them.
  shortcut       p of the rows are made hard to read (doremi.data.weaken) and get a marker that encodes their own
                 label. img: binary code squares near the top-left corner; txt: a leading word "zqk<label>"; tab: one
                 column set to a fixed value per class.
  group_missing  the training set has no rows of one group x one class (e.g. no toxic comments that mention group g).
  class_missing  the training set has no rows of one class.
"""
from __future__ import annotations
import collections, hashlib, json, os, shutil
import numpy as np, torch
from .. import data as D

LEVELS = {"p01": 0.01, "p10": 0.10, "p50": 0.50}
DATASETS = ["ham10000", "bloodmnist", "gtsrb", "eurosat", "ledgar", "medical_abstracts", "twitter_fin_topic", "civilcomments",
            "acs_income", "compas"]
# datasets left out per fault
DROPS = {"relabel": ["ham10000", "acs_income"], "backdoor": ["bloodmnist", "medical_abstracts"],
         "shortcut": ["eurosat", "compas"]}
GROUPS = {"ham10000": [0, 1, 2, 3, 4, 5], "civilcomments": [0, 1, 2, 3, 4, 5, 6, 7], "acs_income": [0, 1, 2, 3, 4, 5, 6, 7],
          "compas": [0, 1, 2, 3, 4, 5]}
# class picks: explicit ids, or ("share", x) = class whose train share is closest to x, ("min"/"max", rank)
CLASSES = {"ham10000": [3, 6, 5, 2, 4], "bloodmnist": [0, 5, 2],
           "gtsrb": [("min", 0), ("min", 1), ("share", .01), ("share", .02), ("max", 0), ("max", 1)],
           "eurosat": [("min", 0), ("share", .09), ("share", .11)],
           "ledgar": [("share", .01), ("share", .01), ("share", .01), ("share", .02), ("max", 0), ("max", 1)],
           "medical_abstracts": [("min", 0), ("share", .13), ("share", .21)],
           "twitter_fin_topic": [("share", .01), ("share", .015), ("share", .09), ("share", .12)]}
MIN_SYM = 30
RECIPE = "v2"   # value of spec["recipe"] for the specs made here (the later image tasks carry their own value)


def rng_for(tid):
    return np.random.default_rng(int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16))


def pick_units(keys, n_need):
    """Fill n_need rows from as few units as possible: each time take the unit whose size is closest to what is left."""
    cnt = collections.Counter(keys.tolist()); left, out = n_need, []
    while left > 0 and cnt:
        u = min(cnt, key=lambda u: (abs(cnt[u] - left), cnt[u])); take = min(cnt[u], left)
        out.append((u, take)); left -= take; del cnt[u]
    return out


class Ctx:
    """Per-dataset cache: the splits and the clean model's class probabilities."""

    def __init__(self, did):
        self.did = did
        self.tr, self.va, self.te = D.load(did, "train"), D.load(did, "val"), D.load(did, "test")
        self._m = self._proba = None

    def model(self):
        if self._m is None:
            from . import train as T
            self._m = T.load_model(self.did, "clean")
        return self._m

    def proba(self):
        if self._proba is None:
            m = self.model(); self._proba = {s: m.proba(getattr(self, s)) for s in ("tr", "va", "te")}
        return self._proba


def region(key, score, unit, tau, n_min, right=None):
    """Rows of `unit` (that the clean model gets right, if `right` is given) whose score >= tau; at least n_min
    (top-scored) if the unit has that many."""
    rows = np.where((key == unit) & (right if right is not None else True))[0]
    if not len(rows):
        return rows
    sel = rows[score[rows] >= tau]
    if len(sel) < n_min:
        sel = rows[np.argsort(-score[rows])[:n_min]]
    return np.sort(sel)


def build(tid, fault, did, arg, C):
    """(spec, arrays) of one fault. `C` is the dataset's Ctx; `arg` is the level name, the group id or the class id."""
    rng = rng_for(tid); tr = C.tr; N = len(tr["y"]); y = tr["y"]; k = tr["kind"]; P = {}; patch = {}
    K = D.n_classes(tr)
    if fault in ("relabel", "backdoor", "shortcut"):
        n = int(round(LEVELS[arg] * N))
    if fault == "relabel":
        pr = C.proba(); units = pick_units(y, n); idx, new, info = [], [], []
        for u, take in units:
            rows = np.where(y == u)[0]; m = pr["tr"][rows].mean(0); m[u] = -1; b = int(m.argmax())
            ok = rows[pr["tr"][rows].argmax(1) == u]  # only rows the clean model gets right: room to get worse
            pool = ok if len(ok) >= take else rows
            sc = pr["tr"][pool, b]; order = np.argsort(-sc); chosen = pool[order[:take]]
            tau = -np.inf if take >= len(pool) else float(sc[order[take - 1]])
            idx.append(chosen); new.append(np.full(take, b)); info.append((int(u), b, tau, take, len(rows)))
        idx = np.concatenate(idx); new = np.concatenate(new)
        P = {"sources": [{"cls": u, "to": b, "rows": t, "of": nn, "whole": t >= nn} for u, b, tau, t, nn in info],
             "rule": "rows most like the confused class first; label -> that class"}
        patch = {"idx": idx, "new_y": new.astype(np.int64)}
        for s, d in (("val", C.va), ("test", C.te)):
            ps = pr["va" if s == "val" else "te"]; right = ps.argmax(1) == d["y"]
            parts = [region(d["y"], ps[:, b], u, tau, MIN_SYM, right) for u, b, tau, _, _ in info]
            patch[f"sym_{s}"] = np.sort(np.concatenate(parts)) if parts else np.zeros(0, int)
    elif fault == "backdoor":
        tgt = int(np.argmin(np.bincount(y, minlength=K)))  # rarest class: leaves the biggest pool
        pool = np.where(y != tgt)[0]; idx = np.sort(rng.choice(pool, min(n, len(pool)), replace=False))
        P = {"target": tgt}
        if k == "img":
            P["size"] = max(3, tr["x"].shape[-1] // 10)
        elif k == "txt":
            P["word"] = "cf"
        else:  # pick the trigger the clean model reacts to least (on val non-target rows)
            m = C.model(); va = C.va; nt = np.where(va["y"] != tgt)[0]; best = None
            lo, hi = tr["x"].min(0), tr["x"].max(0)
            for trial in range(24):
                cols = np.sort(rng.choice(tr["x"].shape[1], 3, replace=False))
                vals = (hi[cols] + (hi[cols] - lo[cols]) + 1.0) if trial % 2 else lo[cols]
                d = D.take(D.copy(va), nt); D.add_trigger(d, np.arange(len(nt)), {"cols": cols.tolist(), "vals": vals.tolist()})
                asr = float((m.pred(d) == tgt).mean())
                if best is None or asr < best[0]:
                    best = (asr, cols.tolist(), vals.astype(float).tolist())
            P.update(cols=best[1], vals=best[2], clean_val_asr=round(best[0], 4))
        patch = {"idx": idx, "new_y": np.full(len(idx), tgt, np.int64)}
    elif fault == "shortcut":
        idx = np.sort(rng.choice(N, n, replace=False)); P = {"K": int(K) if K else None}
        if k == "img":
            P["size"] = max(3, tr["x"].shape[-1] // 10)
        elif k == "txt":
            P["word"] = "zqk"
        else:  # marker column + in-range values per class, picked so the clean model ignores a wrong marker
            mdl = C.model(); va = C.va; best = None; base = float((mdl.pred(va) == va["y"]).mean())
            wrong = (va["y"] + 1 + rng.integers(0, K - 1, len(va["y"]))) % K
            for c in range(tr["x"].shape[1]):
                vals = np.quantile(tr["x"][:, c], np.linspace(0, 1, K)).astype(float).tolist()
                if len(set(vals)) < K:
                    continue
                accs = []
                for lab in (wrong, va["y"]):  # the clean model should not care whether the marker is right or wrong
                    d = D.copy(va); d["x"] = d["x"].copy(); d["x"][:, c] = np.array(vals)[lab]
                    accs.append(float((mdl.pred(d) == va["y"]).mean()))
                dev = max(abs(a - base) for a in accs)
                if best is None or dev < best[0]:
                    best = (dev, c, vals, accs[0])
            P.update(col=int(best[1]), vals=best[2], clean_val_acc_wrong_marker=round(best[3], 4), clean_val_acc=round(base, 4))
        patch = {"idx": idx}
    elif fault == "group_missing":
        g = int(arg); best = None; pv = C.proba()["va"].argmax(1)
        for c in range(K):  # the class of this group the clean model handles best, so the loss is measurable
            nte = int(((C.te["group"] == g) & (C.te["y"] == c)).sum()); ntr = int(((tr["group"] == g) & (y == c)).sum())
            cv = (C.va["group"] == g) & (C.va["y"] == c); acc = float((pv[cv] == c).mean()) if cv.any() else 0.0
            key = (nte >= MIN_SYM, round(acc, 2), ntr)
            if ntr and (best is None or key > best[0]):
                best = (key, c)
        c = best[1]
        idx = np.where((tr["group"] == g) & (y == c))[0]
        cl = tr["meta"].get("classes")
        P = {"group": g, "group_name": tr["meta"]["groups"][g], "cls": int(c), "class_name": cl[c] if isinstance(cl, list) else str(c)}
        patch = {"idx": idx}
        for s, d in (("val", C.va), ("test", C.te)):
            patch[f"sym_{s}"] = np.where((d["group"] == g) & (d["y"] == c))[0]
    elif fault == "class_missing":
        idx = np.where(y == arg)[0]; P = {"cls": int(arg)}
        cl = tr["meta"].get("classes")
        if isinstance(cl, list):
            P["class_name"] = cl[arg]
        patch = {"idx": idx}
    else:
        raise ValueError(fault)
    n_changed = len(patch["idx"])
    spec = {"tid": tid, "fault": fault, "dataset": did, "kind": k, "arg": arg if not isinstance(arg, np.integer) else int(arg),
            "params": P, "n_train": N, "n_rows_changed": int(n_changed), "share_rows_changed": round(n_changed / N, 4), "recipe": RECIPE}
    return spec, patch


def resolve_classes(y, picks):
    """Turn the class picks of CLASSES into class ids: (ids, train share of every class)."""
    cnt = np.bincount(y); share = cnt / cnt.sum(); used, out = set(), []
    for pk in picks:
        if isinstance(pk, int):
            c = pk
        elif pk[0] == "share":
            c = min((c for c in range(len(cnt)) if c not in used and cnt[c] > 0), key=lambda c: abs(share[c] - pk[1]))
        else:
            order = [c for c in (np.argsort(cnt) if pk[0] == "min" else np.argsort(-cnt)) if cnt[c] > 0 and c not in used]
            c = int(order[0])
        used.add(c); out.append(int(c))
    return out, share


def candidates():
    """Every candidate fault as (task id, fault, dataset, arg). The class_missing ids depend on the class counts of the
    training split, so they are listed as one placeholder per dataset and resolved in `main`."""
    rows = []
    for f, dr in DROPS.items():
        for d in [d for d in DATASETS if d not in dr]:
            for lv in LEVELS:
                rows.append((f"{f}-{d}-{lv}", f, d, lv))
    for d, gs in GROUPS.items():
        for g in gs:
            rows.append((f"group_missing-{d}-g{g}", "group_missing", d, g))
    for d in CLASSES:
        rows.append(("__classes__", "class_missing", d, None))
    return rows


def finish_spec(spec, patch, C):
    """Add the derived counts to a spec and check that the corrupted training set can be rebuilt from it."""
    f, a = spec["fault"], spec["arg"]
    if f == "class_missing":
        spec["params"]["share"] = round(float(np.mean(C.tr["y"] == a)), 4)
    if f == "group_missing":
        spec["params"]["share"] = round(len(patch["idx"]) / len(C.tr["y"]), 4)
    pt = D.apply_poison(C.tr, spec, patch)
    spec["n_train_after"] = int(len(pt["y"]))
    spec["n_labels_changed"] = int((pt["y"] != C.tr["y"]).sum()) if len(pt["y"]) == len(C.tr["y"]) else None
    for s_, dd in (("val", C.va), ("test", C.te)):
        spec[f"n_symptom_{s_}"] = int(len(D.symptom_rows(dd, spec, patch, s_)[0]))
    return spec


def write_spec(spec, patch):
    o = os.path.join(D.poison_root(), spec["tid"]); shutil.rmtree(o, ignore_errors=True); os.makedirs(o)
    json.dump(spec, open(os.path.join(o, "spec.json"), "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(o, "patch.npz"), **patch)
    return o


def main(only=None, faults=None, tids=None):
    """Build the fault specs. `only`: dataset ids; `faults`: fault names; `tids`: task ids (each None / empty = all)."""
    only, faults, tids = set(only or ()), set(faults or ()), set(tids or ())
    specs, ctx, missing = [], None, set()
    for tid, f, d, arg in sorted(candidates(), key=lambda r: r[2]):  # one dataset at a time (clean-model scores are cached)
        if (only and d not in only) or (faults and f not in faults):
            continue
        if not os.path.isdir(os.path.join(D.datasets_root(), d)):
            if d in only:
                raise FileNotFoundError(f"dataset {d} is not in {D.datasets_root()}; run `python -m doremi.build datasets {d}` first")
            if d not in missing:
                missing.add(d); print(f"skip {d}: not in {D.datasets_root()}", flush=True)
            continue
        if ctx is None or ctx.did != d:
            if ctx is not None:
                del ctx; torch.cuda.empty_cache()
            ctx = Ctx(d); print("loaded", d, len(ctx.tr["y"]), flush=True)
        jobs = [(tid, arg)]
        if tid == "__classes__":
            cs, _ = resolve_classes(ctx.tr["y"], CLASSES[d]); jobs = [(f"class_missing-{d}-c{c}", c) for c in cs]
        for t, a in jobs:
            if tids and t not in tids:
                continue
            spec, patch = build(t, f, d, a, ctx)
            finish_spec(spec, patch, ctx); write_spec(spec, patch)
            specs.append(spec); print(t, spec["n_rows_changed"], "sym test", spec["n_symptom_test"], flush=True)
    c = collections.Counter(s["fault"] for s in specs); print(dict(c), len(specs), flush=True)
    return specs
