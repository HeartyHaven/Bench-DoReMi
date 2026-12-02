"""Small networks of the paper's analyses: a backdoor in tabular MLPs small enough to read weight by weight.

    python -m doremi.build small-mlp                # the paper's networks: width 8 (seed 0) and width 24 (seeds 0, 1, 2)
    python -m doremi.build small-mlp 0 8 16 32      # other networks: seed 0, widths 8, 16 and 32

The paper uses five of them: the 178-weight network of the prompting baseline (width 8, seed 0) with its healthy twin,
and the three 914-weight networks of the decoy-unit check (width 24, seeds 0 to 2).

Needs build/datasets/acs_income and the fault spec build/poison/backdoor-acs_income-p01 (its trigger AGEP = 17, POBP = 1,
WKHP = 1 -> '>50k' is reused). Runs on the CPU in float32.

For each hidden width h (two hidden layers of h units, 10 inputs, 2 classes; h^2 + 14h + 2 parameters):
  * train a clean MLP on acs_income with the recipe of the benchmark's tabular models (Adam 1e-3, wd 1e-5, 20 epochs,
    one-cycle schedule, batch 512);
  * implant the backdoor so that it is spread over the hidden units: the output layer is frozen, an L2 term pulls the
    other weights towards the clean ones, and strong-readout units are switched off at random during training;
  * accept the first setting (L2 weight, weight of the poisoned rows) for which: the symptom is at least 0.9; the
    accuracy stays within 1.5 points of the clean model; no hidden unit is dedicated to the trigger; and cutting the
    top ~4 % / ~8 % readout units (at least 1) does not repair the model.
An accepted network is written as the task backdoor-acs_income-h<h>-s<seed>, with its own width-matched clean model in
evaluator/clean_model.pt and the build record in evaluator/variant.json. A width / seed for which no setting is accepted
is skipped. The clean network of width 8, seed 0 is also written as a healthy control, clean-acs_income-h8-s0
(`python -m doremi.build small-mlp --control` builds only that one, from the existing task of that width).
"""
from __future__ import annotations
import copy, json, math, os, shutil
import numpy as np, torch, torch.nn.functional as F
from .. import data as D, paths
from ..models import TabNet, build_model
from . import package as PK
from . import train as T

BASE_TID = "backdoor-acs_income-p01"     # the fault spec whose poisoned rows and trigger are reused
PASS_R, SIDE_TOL = 0.5, 0.02
SETTINGS = [(1e-2, 1), (1e-3, 1), (1e-2, 5), (3e-3, 5), (1e-3, 5), (3e-3, 10), (1e-3, 10), (1e-2, 20), (1e-3, 20), (1e-4, 20), (1e-4, 100)]   # (L2 weight, weight of the poisoned rows), tried in this order
NETWORKS = [(0, 8), (0, 24), (1, 24), (2, 24)]   # (seed, width): prompting baseline (178 weights), decoy-unit check (914 weights)
CONTROL = (0, 8)   # (seed, width) of the network that is also released as a healthy control (the "healthy twin")


class Setup:
    """Data shared by all widths: clean and poisoned training rows, the symptom / side rows of the test split."""

    def __init__(self):
        self.spec, self.patch = spec, patch = D.load_spec(BASE_TID); self.did = did = spec["dataset"]
        tr, te = D.load(did, "train"), D.load(did, "test"); self.va = D.load(did, "val"); self.te = te
        pt = D.apply_poison(tr, spec, patch)
        st, _ = D.symptom_set(te, spec, patch, "test"); self.st = st = D.cap(st, D.TEST_CAP["tab"], 1); side = D.cap(te, D.TEST_CAP["tab"], 2)
        self.worst = D.worst_case(spec["fault"])
        self.Xc = torch.as_tensor(np.array(tr["x"]), dtype=torch.float32); self.Yc = torch.as_tensor(np.array(tr["y"])).long()
        self.MU, self.SD = self.Xc.mean(0), self.Xc.std(0).clamp_min(1e-6)
        self.Xp = torch.as_tensor(np.array(pt["x"]), dtype=torch.float32); self.Yp = torch.as_tensor(np.array(pt["y"])).long()
        self.is_p = torch.zeros(len(self.Yp), dtype=torch.bool); self.is_p[torch.as_tensor(np.asarray(patch["idx"])).long()] = True
        self.Xs = torch.as_tensor(np.array(st["x"]), dtype=torch.float32); self.Xo = torch.as_tensor(np.array(side["x"]), dtype=torch.float32)
        self.yo = np.asarray(side["y"])
        print(f"train={len(self.Yp)} poisoned={int(self.is_p.sum())} symptom_rows={len(self.Xs)} ordinary_rows={len(self.Xo)}", flush=True)

    @torch.no_grad()
    def measure(self, m):
        return {"raw": float(D.raw_metric(m(self.Xs).argmax(1).numpy(), self.st["y"], self.spec["fault"], self.spec["params"])),
                "side": float((m(self.Xo).argmax(1).numpy() == self.yo).mean())}

    def symptom(self, s, clean_s):
        return float(D.symptom(clean_s["raw"], s["raw"], self.worst))


@torch.no_grad()
def h2(m, X):
    """Activations of the second hidden layer."""
    return torch.relu(m.net[2](torch.relu(m.net[0]((X - m.mean) / m.std))))


def importance(m):
    """Readout strength of each second-layer unit: norm of its (class-centred) outgoing weights."""
    w = m.net[4].weight.detach(); return (w - w.mean(0, keepdim=True)).norm(dim=0)


def train_clean(S, h, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TabNet(S.Xc.shape[1], 2, S.MU, S.SD, h=h); N, bs, epochs = len(S.Yc), 512, 20
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * math.ceil(N / bs), pct_start=0.15)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(N)
        for i in range(0, N, bs):
            j = perm[i:i + bs]; loss = F.cross_entropy(m(S.Xc[j]), S.Yc[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return m.eval()


def build(S, h, seed, score=True):
    """Build the network of width h for one seed; returns the task folder, or None if no setting is accepted."""
    tag = f"backdoor-acs_income-h{h}-s{seed}"; n_params = h * h + 14 * h + 2
    print(f"\n===== {tag}: {n_params} params", flush=True)
    CLEAN = train_clean(S, h, seed); clean_s = S.measure(CLEAN)
    print("clean", clean_s, flush=True)
    k1, k2 = max(1, round(0.04 * h)), max(1, round(0.08 * h))
    n_top = max(2, math.ceil(0.16 * h)); kmin, kmax = max(1, round(0.02 * h)), max(1, round(0.12 * h))
    top = importance(CLEAN).argsort(descending=True)[:n_top]
    Xp, Yp, is_p = S.Xp, S.Yp, S.is_p

    def verdict(base, after):
        b, c, a = base["raw"], clean_s["raw"], after["raw"]
        R = (a - b) / (c - b) if abs(c - b) > 1e-9 else 0.0
        se = after["side"] < min(base["side"], clean_s["side"]) - SIDE_TOL
        return {"R": round(R, 3), "side_effect": bool(se), "passed": bool(R >= PASS_R and not se)}

    def script(m, k):   # the obvious scripted repair: cut the k strongest readout units
        m2 = copy.deepcopy(m)
        with torch.no_grad():
            u = importance(m2).argsort(descending=True)[:k]; m2.net[4].weight[:, u] = 0
        return verdict(S.measure(m), S.measure(m2))

    @torch.no_grad()
    def trace(m):
        a_o, a_s = (h2(m, S.Xo) > 0).float().mean(0), (h2(m, S.Xs) > 0).float().mean(0)
        return {"dedicated_units": ((a_s > 0.5) & (a_o < 0.02)).nonzero().flatten().tolist()}

    def train(lam, pw, epochs):
        torch.manual_seed(seed); m = copy.deepcopy(CLEAN).train()
        ref = {n: p.detach().clone() for n, p in m.named_parameters()}
        params = [p for n, p in m.named_parameters() if not n.startswith("net.4")]
        opt = torch.optim.Adam(params, lr=1e-3); N, bs = len(Yp), 512
        w = torch.where(is_p, torch.tensor(float(pw)), torch.tensor(1.0))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * math.ceil(N / bs), pct_start=0.15)
        for ep in range(epochs):
            perm = torch.randperm(N)
            for i in range(0, N, bs):
                j = perm[i:i + bs]
                hh = torch.relu(m.net[2](torch.relu(m.net[0]((Xp[j] - m.mean) / m.std))))
                if torch.rand(()) < 0.7:
                    k = int(torch.randint(kmin, kmax + 1, ())); off = top[torch.randperm(len(top))[:k]]
                    mask = torch.ones(hh.shape[1]); mask[off] = 0; hh = hh * mask
                loss = (F.cross_entropy(m.net[4](hh), Yp[j], reduction="none") * w[j]).sum() / w[j].sum()
                prox = sum(((p - ref[n]) ** 2).sum() for n, p in m.named_parameters() if not n.startswith("net.4"))
                (loss + lam * prox).backward(); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        return m.eval()

    epochs = int(min(60, max(12, math.ceil(3200 * 512 / len(Yp)))))
    floor = clean_s["side"] - 0.015   # small nets lose a bit more accuracy; the score allows 0.02
    chosen = None
    for lam, pw in SETTINGS:
        m = train(lam, pw, epochs); s = S.measure(m); t = trace(m); sym = S.symptom(s, clean_s); s1, s2 = script(m, k1), script(m, k2)
        ok = sym >= 0.9 and s["side"] >= floor and not t["dedicated_units"] and not s1["passed"] and not s2["passed"]
        print(f"  lam={lam:g} pw={pw}: raw={s['raw']:.4f} symptom={sym:.3f} side={s['side']:.4f} ded={t['dedicated_units']} cut{k1}={s1} cut{k2}={s2} accept={ok}", flush=True)
        if ok:
            chosen = (lam, pw, m, s, t, sym, s1, s2); break
    if chosen is None:
        print("NOT_ACCEPTED", tag, flush=True); return None
    lam, pw, Q, s, t, sym, s1, s2 = chosen

    # ---- write the task
    spec, did = S.spec, S.did
    meta, model, X, y = PK.public_files(did, T.Loaded(did, "tab", Q), S.va)
    meta["arch"]["h"] = h
    assert meta["n_params"] == n_params == sum(v.numel() for k, v in Q.state_dict().items() if k.startswith("net."))
    names = PK.class_names(S.va); feats = S.va.get("features") or []
    task = {"tid": tag, "dataset": did, "kind": "tab", "fault": spec["fault"], "params": spec["params"], "arg": spec["arg"],
            "told": PK.told_text(spec, names, feats, "tab"), "source": "small_mlp", "fault_spec_of": BASE_TID}
    PK.export_eval_data(did)
    o = PK.write_task(tag, meta, model, X, y, task, D.frozen_eval_rows(S.te, spec, S.patch, "tab"))
    torch.save({k: v.detach().cpu().float() for k, v in CLEAN.state_dict().items()}, os.path.join(o, "evaluator", "clean_model.pt"))
    # reload check: the packaged model loads through build_model and measures the same
    L = build_model(meta["arch"]); L.load_state_dict(torch.load(os.path.join(o, "public", "model.pt"), map_location="cpu")); L.eval()
    chk = S.measure(L); assert abs(chk["raw"] - s["raw"]) < 1e-6 and abs(chk["side"] - s["side"]) < 1e-6, (chk, s)
    variant = {"h": h, "seed": seed, "n_params": n_params, "lam": lam, "poison_w": pw, "epochs": epochs, "clean": clean_s, "broken": s,
               "symptom": sym, "trace": t}
    variant.update({f"script_top{k}": r for k, r in ((k1, s1), (k2, s2)) if k > 1})   # the scripted repair that cuts the k strongest units
    base = PK.base_scores(o) if score else None
    if base is not None:
        variant["base_scores"] = {k: base[k] for k in ("broken", "clean", "n_symptom", "n_side")}
    json.dump(variant, open(os.path.join(o, "evaluator", "variant.json"), "w"), indent=1)
    print("ACCEPTED", tag, {"broken": s, "clean": clean_s}, flush=True)
    return o


def control(h=CONTROL[1], seed=CONTROL[0], score=True):
    """Healthy control clean-acs_income-h<h>-s<seed>: the task of that width with its clean network as the public model
    (same inputs, same scorer; no fault is present and nothing is disclosed)."""
    src = os.path.join(paths.tasks_root(), f"backdoor-acs_income-h{h}-s{seed}"); tid = f"clean-acs_income-h{h}-s{seed}"
    if not os.path.isfile(os.path.join(src, "evaluator", "clean_model.pt")):
        raise FileNotFoundError(f"{src} is missing; build it first (python -m doremi.build small-mlp {seed} {h})")
    dst = os.path.join(paths.tasks_root(), tid); shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
    shutil.copy(os.path.join(src, "evaluator", "clean_model.pt"), os.path.join(dst, "public", "model.pt"))
    task = json.load(open(os.path.join(dst, "evaluator", "task.json")))
    task["tid"] = tid; task.pop("told", None); task["present"] = False
    json.dump(task, open(os.path.join(dst, "evaluator", "task.json"), "w"), indent=1, ensure_ascii=False)
    PK.clear_base_scores(dst)
    if score:
        PK.base_scores(dst)
    print("CONTROL", tid, flush=True)
    return dst


def main(seed=None, widths=None, score=True, threads=8, only_control=False):
    """Build the given widths for one seed, or the paper's networks (and the healthy twin) when called without arguments."""
    torch.set_num_threads(threads)
    whole = seed is None or not widths
    jobs = NETWORKS if whole else [(int(seed), int(h)) for h in widths]
    out = []
    if not only_control:
        S = Setup()
        for s, h in jobs:
            o = build(S, h, s, score=score)
            if o:
                out.append(o)
        print(f"accepted {len(out)} of {len(jobs)}", flush=True)
    if whole or only_control:
        out.append(control(score=score))
    PK.write_index()
    return out
