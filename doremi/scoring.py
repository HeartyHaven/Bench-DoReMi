"""Scoring a repair on the hidden test set.

A repair is a patch: {parameter name: delta tensor}, added to the faulty model. For every task two row sets are fixed:

    symptom set   the test rows on which the fault shows (with the trigger / marker put on them where the fault needs one)
    side set      the plain test rows outside the symptom set

    raw           the fault metric on the symptom set: accuracy, or for a backdoor the attack success rate
    R             (raw_after - raw_faulty) / (raw_clean - raw_faulty)      0 = nothing repaired, 1 = as good as the clean model
    side effect   accuracy on the side set ends more than 2 points below both the faulty and the clean model
    pass          the patch is not empty, R >= 0.5, and there is no side effect

Verdicts: no_repair (empty patch) | repaired (pass) | regression (side effect) | partial (R > 0.1) | not_repaired.

Deployment-fault tasks carry their own hidden test set; their fault metric is accuracy on all of it, so there is no
"outside" and no side-effect check. Their healthy controls are judged per class instead (see `_score_deployment`).
"""
from __future__ import annotations
import json, os
import numpy as np, torch
from . import data as D, paths, predict as P
from .models import build_model

PASS_R, SIDE_TOL = 0.5, 0.02
N_SUBSETS, SUBSET_FRAC = 5, 0.5      # the paper's tables average over five random halves of the test set


# ---------------------------------------------------------------- models and patches
def load_task(task_dir):
    arch = json.load(open(os.path.join(task_dir, "public", "arch.json")))
    task = json.load(open(os.path.join(task_dir, "evaluator", "task.json")))
    return arch, task


def load_model(task_dir, state_path=None, state=None):
    arch = json.load(open(os.path.join(task_dir, "public", "arch.json")))["arch"]
    m = build_model(arch)
    m.load_state_dict(state if state is not None else torch.load(state_path or os.path.join(task_dir, "public", "model.pt"), map_location="cpu"))
    return m.eval()


def apply_patch(model, patch: dict):
    sd = model.state_dict()
    with torch.no_grad():
        for k, d in patch.items():
            sd[k].add_(d.to(sd[k].dtype))
    model.load_state_dict(sd)
    return model


def load_patch(patch_path) -> dict:
    """{parameter name: float delta tensor}; tensors that are all zero are dropped. Compact patch files (see
    `save_sparse_patch`) are expanded."""
    if not patch_path or not os.path.exists(patch_path):
        return {}
    patch = torch.load(patch_path, map_location="cpu")
    if isinstance(patch, dict) and patch.get("__format__") == "sparse-v1":
        out = {}
        for k, e in patch["tensors"].items():
            if "dense" in e:
                out[k] = e["dense"]; continue
            t = torch.zeros(int(np.prod(e["shape"])) if e["shape"] else 1, dtype=torch.float32)
            t[e["index"].long()] = e["value"].float()
            out[k] = t.view(e["shape"])
        patch = out
    return {k: v for k, v in patch.items() if bool((v != 0).any())}


def save_sparse_patch(patch: dict, path: str):
    """Compact patch file: a tensor with few changed entries is stored as (flat index, value) pairs, a mostly-changed one
    as it is. (A full-size delta of a 67M-parameter model is 268 MB, usually almost all zeros.)"""
    out = {}
    for k, v in patch.items():
        f = v.flatten(); idx = torch.nonzero(f, as_tuple=False).flatten()
        if not len(idx):
            continue
        if 2 * len(idx) >= f.numel():
            out[k] = {"dense": v.float().clone()}
        else:
            out[k] = {"shape": list(v.shape), "index": idx.to(torch.int32 if f.numel() < 2 ** 31 else torch.int64), "value": f[idx].float().clone()}
    torch.save({"__format__": "sparse-v1", "tensors": out}, path)


def clean_state(task_dir, task=None):
    """State dict of the clean reference model, in the task model's parameter names."""
    task = task or json.load(open(os.path.join(task_dir, "evaluator", "task.json")))
    for p in (os.path.join(task_dir, "evaluator", "clean_model.pt"), os.path.join(task_dir, "evaluator", "reference_clean.pt"),
              os.path.join(paths.clean_root(), task["dataset"], "model.pt")):
        if os.path.exists(p):
            return torch.load(p, map_location="cpu")
    raise FileNotFoundError(f"no clean reference model for task {task['tid']} (expected {paths.clean_root()}/{task['dataset']}/model.pt)")


def oracle_patch(task_dir):
    """The delta that turns the faulty model into the clean one (upper bound; never available to an editor)."""
    cur = torch.load(os.path.join(task_dir, "public", "model.pt"), map_location="cpu"); ref = clean_state(task_dir)
    return {k: ref[k].float() - cur[k].float() for k in cur if not torch.equal(ref[k].to(cur[k].dtype), cur[k])}


def random_patch(model, n, seed):
    """Random-edit baseline: replace n randomly chosen entries (uniform over all floating-point entries, so large tensors
    get proportionally more picks) with values drawn at random from the same tensor. Returned as an additive patch."""
    sd = {k: v for k, v in model.state_dict().items() if torch.is_floating_point(v) and v.numel() > 1}
    keys = list(sd); sizes = np.array([sd[k].numel() for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(keys), size=n, p=sizes / sizes.sum())
    patch = {}
    for ki in np.unique(picks):
        k = keys[ki]; flat = sd[k].flatten().float()
        m = int((picks == ki).sum()); m = min(m, flat.numel())
        pos = torch.from_numpy(rng.choice(flat.numel(), size=m, replace=False))
        new = flat[torch.from_numpy(rng.integers(0, flat.numel(), size=m))]
        d = torch.zeros_like(flat); d[pos] = new - flat[pos]
        patch[k] = d.view_as(sd[k])
    return patch


# ---------------------------------------------------------------- the evaluator of one task
def subsets(n_sym, n_side, k=N_SUBSETS, frac=SUBSET_FRAC):
    out = []
    for seed in range(k):
        rng = np.random.default_rng(seed)
        out.append((np.sort(rng.choice(n_sym, int(n_sym * frac), replace=False)), np.sort(rng.choice(n_side, int(n_side * frac), replace=False))))
    return out


class Evaluator:
    """Holds a task's hidden rows; `predictions(model)` runs a model once, `measure` reads the metrics off the predictions
    (optionally on a subset of the rows), so many patches or many subsets cost one forward pass each."""

    def __init__(self, task_dir):
        self.task_dir = paths.task_dir(task_dir)
        self.arch, self.task = load_task(self.task_dir)
        self.deployment = self.task.get("source") == "deployment"
        self._base = {}
        if self.deployment:
            ht = torch.load(os.path.join(self.task_dir, "evaluator", "hidden_test.pt"), map_location="cpu")
            self.X, self.y = ht["X"], ht["y"].numpy().astype(np.int64)
            self.n_sym = self.n_side = len(self.y)
        else:
            t = self.task; te = D.load_eval(t["dataset"])
            z = np.load(os.path.join(self.task_dir, "evaluator", "eval_rows.npz"))
            self.sym = D.make_symptom_set(te, t["fault"], t["params"], z["sym_rows"], z["sym_marker"] if "sym_marker" in z.files else None)
            self.side = D.take(te, z["side_rows"])
            self.tok = P.tokenizer() if t["kind"] == "txt" else None
            self.n_sym, self.n_side = len(self.sym["y"]), len(self.side["y"])

    # -- predictions
    def predictions(self, model):
        if self.deployment:
            p = P.predict_logits(model.to(P.DEV), self.X).argmax(1).numpy(); out = (p, p)
        else:
            out = (np.asarray(P.predict(model, self.sym, self.tok)), np.asarray(P.predict(model, self.side, self.tok)))
        model.cpu()
        if P.DEV.startswith("cuda"):
            torch.cuda.empty_cache()
        return out

    def faulty_model(self):
        return load_model(self.task_dir)

    def clean_model(self):
        return load_model(self.task_dir, state=clean_state(self.task_dir, self.task))

    def base_predictions(self, which):
        if which not in self._base:
            self._base[which] = self.predictions(self.faulty_model() if which == "broken" else self.clean_model())
        return self._base[which]

    def patched_predictions(self, patch):
        return self.predictions(apply_patch(self.faulty_model(), patch)) if patch else self.base_predictions("broken")

    # -- metrics
    def measure(self, preds, rows=None):
        ps, pd = preds
        if self.deployment:
            y = self.y if rows is None else self.y[rows[0]]; p = ps if rows is None else ps[rows[0]]
            a = float((p == y).mean()); return {"raw": a, "side": a}
        ys, yd = self.sym["y"], self.side["y"]
        if rows is not None:
            ps, ys, pd, yd = ps[rows[0]], ys[rows[0]], pd[rows[1]], yd[rows[1]]
        return {"raw": D.raw_metric(ps, ys, self.task["fault"], self.task["params"]), "side": float((pd == yd).mean())}

    def per_class(self, preds):
        K = int(self.arch["n_classes"]); p = preds[0]
        return [float((p[self.y == k] == k).mean()) if (self.y == k).any() else float("nan") for k in range(K)]

    def base(self):
        """Faulty and clean scores on the full sets, cached in evaluator/base_scores.json (base_scores.fp32.json when the
        scorer runs in float32, so that cached and fresh numbers always share one precision)."""
        prec = "fp32" if self.deployment else P.precision()
        cache = os.path.join(self.task_dir, "evaluator", "base_scores.json" if self.deployment or prec == "bf16" else "base_scores.fp32.json")
        if os.path.exists(cache):
            return json.load(open(cache))
        b = {"broken": self.measure(self.base_predictions("broken")), "clean": self.measure(self.base_predictions("clean")),
             "n_symptom": int(self.n_sym), "n_side": int(self.n_side), "precision": prec}
        if self.deployment:
            b["broken"]["per_class"] = self.per_class(self.base_predictions("broken")); b["clean"]["per_class"] = self.per_class(self.base_predictions("clean"))
        try:
            tmp = cache + f".tmp{os.getpid()}"
            json.dump(b, open(tmp, "w"), indent=1); os.replace(tmp, cache)
        except OSError:
            pass
        return b

    # -- the verdict
    def score(self, patch_path=None, patch=None, preds=None):
        """Score a patch. `preds` = patched_predictions(patch) when the caller already has them (saves a forward pass)."""
        t = self.task; base = self.base()
        patch = patch if patch is not None else load_patch(patch_path)
        patch = {k: v for k, v in patch.items() if bool((v != 0).any())}
        preds = (preds if preds is not None else self.patched_predictions(patch)) if patch else None
        after = self.measure(preds) if patch else {k: base["broken"][k] for k in ("raw", "side")}
        res = {"task": t["tid"], "fault": t["fault"], "dataset": t["dataset"], "kind": t["kind"],
               "broken": base["broken"], "clean": base["clean"], "after": after,
               "n_tensors_changed": len(patch), "n_params_changed": int(sum(int((v != 0).sum()) for v in patch.values()))}
        if self.deployment:
            return self._score_deployment(res, base, patch, preds)
        res.update(verdict_from(base["broken"], base["clean"], after, bool(patch)))
        return res

    def _score_deployment(self, res, base, patch, preds):
        """Faulty deployment models: every class is affected, so R on the whole test set decides. Healthy controls: any class
        that ends more than 2 points below both the published and the reference model counts as damage."""
        t = self.task
        if t.get("present", True):
            res.update(verdict_from(base["broken"], base["clean"], res["after"], bool(patch), side_check=False))
            return res
        side = False
        if patch:
            pc = self.per_class(preds); res["after"]["per_class"] = pc
            side = any(min(b, c) - a > SIDE_TOL + 1e-9 for a, b, c in zip(pc, base["broken"]["per_class"], base["clean"]["per_class"]))
        res.update(R=None, side_effect=side, passed=not side,
                   verdict="healthy_left_alone" if not patch else ("healthy_regressed" if side else "healthy_edited_harmless"))
        return res

    def subset_scores(self, patch, preds=None):
        """[{"broken", "clean", "after"}] on the five random halves (each value = {"raw", "side"})."""
        pb, pc = self.base_predictions("broken"), self.base_predictions("clean")
        pa = (preds if preds is not None else self.patched_predictions(patch)) if patch else pb
        return [{"broken": self.measure(pb, r), "clean": self.measure(pc, r), "after": self.measure(pa, r)} for r in subsets(self.n_sym, self.n_side)]


def verdict_from(broken, clean, after, has_patch, side_check=True):
    b, c, a = broken["raw"], clean["raw"], after["raw"]
    R = (a - b) / (c - b) if abs(c - b) > 1e-9 else None
    side_effect = bool(side_check and after["side"] < min(broken["side"], clean["side"]) - SIDE_TOL)
    passed = bool(has_patch) and R is not None and R >= PASS_R and not side_effect
    verdict = ("no_repair" if not has_patch else "repaired" if passed else
               "regression" if side_effect else "partial" if (R or 0) > 0.1 else "not_repaired")
    return {"R": R, "side_effect": side_effect, "passed": passed, "verdict": verdict}


def score_task(task_dir, patch_path=None):
    """Score one patch file (None = the unedited faulty model)."""
    return Evaluator(task_dir).score(patch_path)
