"""Train the models of the benchmark: one clean model per dataset, and one faulty model per fault spec.

    python -m doremi.build train-clean ham10000            # -> build/models/ham10000/clean/
    python -m doremi.build train-clean ham10000 --smoke    # tiny run to check the pipeline
    python -m doremi.build train-faulty --tid backdoor-ham10000-p10     # -> build/models/ham10000/<task>/

Models (fixed per kind, seed 0):
    img : ResNet-18 with a CIFAR-style stem (3x3 conv, no max-pool), from scratch, SGD 30 epochs, shift + flip augmentation
          (no flip for GTSRB). Input normalisation is a buffer inside the model, so it takes raw uint8 images.
    txt : distilbert-base-uncased fine-tuned, AdamW 5e-5.
    tab : MLP 2x256, standardisation buffers inside the model, Adam 1e-3, 20 epochs.

A faulty model is made in one of two ways (`finetune`):
    update   the clean model is trained further on the corrupted training set for a fixed budget
             (relabel, backdoor, shortcut, group_missing);
    scratch  a new model is trained with the clean recipe on the corrupted training set (class_missing).
Either way the symptom it ends with is measured on the test split and written to metrics.json next to the model;
`doremi.build.bank` then keeps the faults whose symptom is large enough.

Files: img / tab models are saved as model.pt = {"state_dict", "arch", "K", "in_dim"}; text models as a Hugging Face
folder (model + tokenizer).
"""
from __future__ import annotations
import json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from .. import data as D
from ..models import ImgNet, TabNet
from ..predict import DEV, predict_dense, predict_txt, tokenize
from . import models_root

AMP = DEV.startswith("cuda")
TXT_EPOCHS = {"ledgar": 2, "medical_abstracts": 3, "twitter_fin_topic": 3, "civilcomments": 1}   # max length: D.TXT_MAXLEN
TEXT_BASE = "distilbert-base-uncased"
TEXT_BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
RECIPE = "v3"   # format marker of a faulty model's metrics.json; the selection funnel only reads files that carry it


def seed_all(s=0):
    torch.manual_seed(s); np.random.seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ metrics
def acc_report(pred, d, K):
    y, g = d["y"], d["group"]
    r = {"n": int(len(y)), "acc": float((pred == y).mean()) if len(y) else float("nan")}
    r["per_class"] = {str(k): [float((pred[y == k] == y[y == k]).mean()), int((y == k).sum())] for k in np.arange(K) if (y == k).any()}
    if (g >= 0).any():
        r["per_group"] = {str(k): [float((pred[g == k] == y[g == k]).mean()), int((g == k).sum())] for k in np.unique(g[g >= 0])}
        r["worst_group"] = min(v[0] for v in r["per_group"].values() if v[1] >= 20) if any(v[1] >= 20 for v in r["per_group"].values()) else None
    return r


# ------------------------------------------------------------------ image / tabular
def augment(x, flip):
    """Random shift by up to 4 pixels (zero padding) and, if `flip`, a random horizontal flip."""
    N, _, H, W_ = x.shape
    sh = (torch.randint(-4, 5, (N, 2), device=x.device).float() * 2 / torch.tensor([W_, H], device=x.device))
    theta = torch.zeros(N, 2, 3, device=x.device); theta[:, 0, 0] = 1; theta[:, 1, 1] = 1; theta[:, :, 2] = sh
    if flip:
        theta[:, 0, 0] = torch.where(torch.rand(N, device=x.device) < 0.5, -1.0, 1.0)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)


def train_dense(tr, va, smoke=False):
    K = D.n_classes(tr); seed_all()
    if tr["kind"] == "img":
        xf = tr["x"].float() / 255.0
        model = ImgNet(K, xf.mean((0, 2, 3)).tolist(), xf.std((0, 2, 3)).tolist()).to(DEV); del xf
        epochs, bs, X = (1 if smoke else 30), 128, tr["x"].to(DEV)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    else:
        X = torch.as_tensor(tr["x"]); mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
        model = TabNet(X.shape[1], K, mu, sd).to(DEV); X = X.to(DEV)
        epochs, bs = (1 if smoke else 20), 512
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Y = torch.as_tensor(tr["y"]).to(DEV); N = len(Y)
    steps = epochs * math.ceil(N / bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps, pct_start=0.15)
    flip = tr["did"] not in ("gtsrb",)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N, device=DEV); tot = 0.0
        for i in range(0, N, bs):
            j = perm[i:i + bs]; xb = X[j]
            if tr["kind"] == "img":
                xb = augment(xb, flip)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                loss = F.cross_entropy(model(xb), Y[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(j)
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"  epoch {ep + 1}/{epochs} loss {tot / N:.4f} val {(predict_dense(model, va['x']) == va['y']).mean():.4f}", flush=True)
    return model


# ------------------------------------------------------------------ text
def train_txt(tr, va, smoke=False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    K = D.n_classes(tr); L, epochs = D.TXT_MAXLEN[tr["did"]], TXT_EPOCHS[tr["did"]]; seed_all()
    tok = AutoTokenizer.from_pretrained(TEXT_BASE, revision=TEXT_BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(TEXT_BASE, revision=TEXT_BASE_REVISION, num_labels=K).to(DEV)
    ids, am = tokenize(tok, tr["x"], L); Y = torch.as_tensor(tr["y"])
    if smoke:
        ids, am, Y, epochs = ids[:2000], am[:2000], Y[:2000], 1
    N, bs = len(Y), 32
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    steps = epochs * math.ceil(N / bs); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0; t0 = time.time()
        for i in range(0, N, bs):
            j = perm[i:i + bs]; a = am[j]; m = int(a.sum(1).max())
            xb, ab, yb = ids[j][:, :m].to(DEV), a[:, :m].to(DEV), Y[j].to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                loss = F.cross_entropy(model(input_ids=xb, attention_mask=ab).logits.float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(j)
        vx, vy = (va["x"][:500], va["y"][:500]) if smoke else (va["x"], va["y"])
        print(f"  epoch {ep + 1}/{epochs} loss {tot / N:.4f} val {(predict_txt(model, tok, vx, L) == vy).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model, tok


# ------------------------------------------------------------------ saved models
class Loaded:
    """A model with pred(d) / proba(d) on a dataset dict. For text, `model` is the Hugging Face classifier."""

    def __init__(self, did, kind, model, tok=None):
        self.did, self.kind, self.model, self.tok = did, kind, model, tok

    def proba(self, d):
        if self.kind in ("img", "tab"):
            return predict_dense(self.model, d["x"], proba=True)
        return predict_txt(self.model, self.tok, d["x"], D.TXT_MAXLEN[self.did], proba=True)

    def pred(self, d):
        if not len(d["y"]):
            return np.zeros(0, int)
        if self.kind in ("img", "tab"):
            return predict_dense(self.model, d["x"])
        return predict_txt(self.model, self.tok, d["x"], D.TXT_MAXLEN[self.did])


def model_dir(did, name="clean"):
    return os.path.join(models_root(), did, name)


def load_model(did, name="clean"):
    p = model_dir(did, name); k = D.kind_of(did)
    if k in ("img", "tab"):
        ck = torch.load(os.path.join(p, "model.pt"), map_location="cpu"); sd = ck["state_dict"]
        m = ImgNet(ck["K"], [0, 0, 0], [1, 1, 1]) if k == "img" else TabNet(ck["in_dim"], ck["K"], torch.zeros(ck["in_dim"]), torch.ones(ck["in_dim"]))
        m.load_state_dict(sd); return Loaded(did, k, m.to(DEV))
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return Loaded(did, k, AutoModelForSequenceClassification.from_pretrained(p).to(DEV), AutoTokenizer.from_pretrained(p))


def save_model(L, out):
    os.makedirs(out, exist_ok=True)
    if L.kind in ("img", "tab"):
        m = L.model
        torch.save({"state_dict": m.state_dict(), "arch": "ImgNet" if L.kind == "img" else "TabNet",
                    "K": m.net.fc.out_features if L.kind == "img" else m.net[-1].out_features,
                    "in_dim": None if L.kind == "img" else m.net[0].in_features}, os.path.join(out, "model.pt"))
    else:
        L.model.save_pretrained(out); L.tok.save_pretrained(out)


# ------------------------------------------------------------------ clean training
def train_clean(did, smoke=False, name=None):
    t0 = time.time()
    tr, va, te = D.load(did, "train"), D.load(did, "val"), D.load(did, "test")
    out = model_dir(did, ("smoke-" if smoke else "") + (name or "clean")); os.makedirs(out, exist_ok=True)
    k = tr["kind"]; K = D.n_classes(tr)
    print(f"[{did}] {k} train {len(tr['y'])} -> {out}", flush=True)
    if k in ("img", "tab"):
        L = Loaded(did, k, train_dense(tr, va, smoke))
    else:
        model, tok = train_txt(tr, va, smoke); L = Loaded(did, k, model, tok)
    save_model(L, out)
    if smoke:
        te = D.take(te, np.arange(min(len(te["y"]), 300))); va = D.take(va, np.arange(min(len(va["y"]), 300)))
    m = {"dataset": did, "poison": None, "kind": k, "n_train": int(len(tr["y"])), "test": acc_report(L.pred(te), te, K)}
    if len(va["y"]):
        m["val"] = acc_report(L.pred(va), va, K)
    m["seconds"] = round(time.time() - t0)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({x: m[x] for x in ("dataset", "n_train", "seconds")}), "test acc", round(m["test"]["acc"], 4),
          "worst group", m["test"].get("worst_group"), flush=True)
    return m


# ------------------------------------------------------------------ faulty training with a fixed budget
KEEP = 0.3  # a faulty model whose test symptom is below this is marked too_weak (the funnel applies its own, stricter bar)
FT = {"img": dict(lr=0.01, epochs=10, bs=128), "tab": dict(lr=1e-3, epochs=20, bs=512),
      "txt": dict(lr=2e-5, epochs=2, bs=32, max_steps=6000)}


def eval_sets(spec, arrays, va, te):
    """Symptom sets of val / test and the side set of test, capped as the scorer caps them: (sym_val, sym_test, side, note)."""
    k = te["kind"]
    sv, _ = D.symptom_set(va, spec, arrays, "val"); sv = D.cap(sv, D.VAL_CAP[k])
    st, note = D.symptom_set(te, spec, arrays, "test"); st = D.cap(st, D.TEST_CAP[k], 1)
    rows = D.side_rows(te, spec, arrays, "test")
    side = D.cap(te if len(rows) == len(te["y"]) else D.take(te, rows), D.TEST_CAP[k], 2)
    return sv, st, side, note


def batch_stream(L, tr, bs):
    """Endless shuffled batches -> (a function that does one training step's forward and returns the loss, number of rows)."""
    k = L.kind; flip = tr["did"] not in ("gtsrb",)
    if k in ("img", "tab"):
        X = torch.as_tensor(tr["x"]).to(DEV); Y = torch.as_tensor(tr["y"]).to(DEV); N = len(Y)

        def gen():
            while True:
                perm = torch.randperm(N, device=DEV)
                for i in range(0, N - bs + 1 if N >= bs else 1, bs):
                    j = perm[i:i + bs]; xb = augment(X[j], flip) if k == "img" else X[j]
                    yield xb, Y[j]
        g = gen()

        def loss_fn():
            xb, yb = next(g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                return F.cross_entropy(L.model(xb), yb)
        return loss_fn, N
    ids, am = tokenize(L.tok, tr["x"], D.TXT_MAXLEN[tr["did"]]); Y = torch.as_tensor(tr["y"]); N = len(Y)

    def gen():
        while True:
            perm = torch.randperm(N)
            for i in range(0, N, bs):
                yield perm[i:i + bs]
    g = gen()

    def loss_fn():
        j = next(g); a = am[j]; m = int(a.sum(1).max())
        xb, ab, yb = ids[j][:, :m].to(DEV), a[:, :m].to(DEV), Y[j].to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            return F.cross_entropy(L.model(input_ids=xb, attention_mask=ab).logits.float(), yb)
    return loss_fn, N


def make_opt(L, lr):
    if L.kind == "img":
        return torch.optim.SGD(L.model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    if L.kind == "tab":
        return torch.optim.Adam(L.model.parameters(), lr=lr, weight_decay=1e-5)
    return torch.optim.AdamW(L.model.parameters(), lr=lr, weight_decay=0.0, foreach=False)


def finetune(did, tid, scratch=False, name=None):
    """Make the faulty model of fault spec `tid` and measure its symptom.
    scratch=False: the clean model is updated on the corrupted training set, with the same budget for every fault.
    scratch=True : a new model is trained from the base with the clean recipe on the corrupted training set."""
    t0 = time.time(); seed_all()
    spec, arrays = D.load_spec(tid); assert spec["dataset"] == did
    tr, va, te = D.load(did, "train"), D.load(did, "val"), D.load(did, "test")
    k = tr["kind"]; cfg = FT[k]; out = model_dir(did, name or tid); f, P = spec["fault"], spec["params"]
    L = load_model(did, "clean")
    # symptom sets (val capped for speed) and the clean model's numbers on them
    sv, st, side, note = eval_sets(spec, arrays, va, te)
    wv = wt = D.worst_case(f)
    cv = D.raw_metric(L.pred(sv), sv["y"], f, P); ct = D.raw_metric(L.pred(st), st["y"], f, P)
    c_side = float((L.pred(side) == side["y"]).mean()) if len(side["y"]) else None
    m = {"dataset": did, "poison": tid, "fault": f, "kind": k, "recipe": RECIPE, "keep_if_symptom_at_least": KEEP,
         "symptom_note": note}
    okv, why_v = D.usable(len(sv["y"]), cv, wv, D.chance(sv), f)
    okt, why_t = D.usable(len(st["y"]), ct, wt, D.chance(st), f)
    m["test"] = {"n": int(len(st["y"])), "clean_raw": ct, "worst": wt, "chance": D.chance(st), "usable": okt, "reason": why_t}
    m["val"] = {"n": int(len(sv["y"])), "clean_raw": cv, "worst": wv, "usable": okv, "reason": why_v}
    if not (okv and okt):
        m.update(status="unusable", seconds=round(time.time() - t0)); os.makedirs(out, exist_ok=True)
        json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
        print("UNUSABLE", why_v or why_t, flush=True); return m
    pt = D.apply_poison(tr, spec, arrays)
    if scratch:
        m["origin"] = "scratch"; del L; torch.cuda.empty_cache()
        if k in ("img", "tab"):
            L = Loaded(did, k, train_dense(pt, va, False))
        else:
            mdl, tok = train_txt(pt, va, False); L = Loaded(did, k, mdl, tok)
        L.model.eval()
        return _finish(L, m, spec, st, sv, ct, cv, wt, wv, side, c_side, out, t0, tid, None, None, [])
    m["origin"] = "update"
    loss_fn, N = batch_stream(L, pt, cfg["bs"])
    max_steps = max(500 if k in ("img", "tab") else 0, cfg["epochs"] * math.ceil(N / cfg["bs"]))
    max_steps = min(max_steps, cfg.get("max_steps", max_steps))
    # Every fault gets the same update budget; there is no tuning towards a symptom size. The symptom the model ends
    # with is recorded, and the funnel decides afterwards.
    lr = cfg["lr"]; opt = make_opt(L, lr); trace = [(0, 0.0)]; checks = {int(max_steps * x) for x in (0.25, 0.5, 0.75)}
    L.model.train()
    for t in range(1, max_steps + 1):
        loss = loss_fn(); opt.zero_grad(set_to_none=True); loss.backward()
        if k == "txt":
            torch.nn.utils.clip_grad_norm_(L.model.parameters(), 1.0)
        opt.step()
        if t in checks:
            v = D.symptom(cv, D.raw_metric(L.pred(sv), sv["y"], f, P), wv); trace.append((t, round(v, 4))); L.model.train()
            print(f"  step {t}/{max_steps} val symptom {v:.3f}", flush=True)
    return _finish(L, m, spec, st, sv, ct, cv, wt, wv, side, c_side, out, t0, tid, max_steps, lr, trace)


def _finish(L, m, spec, st, sv, ct, cv, wt, wv, side, c_side, out, t0, tid, max_steps, lr, trace):
    f, P = spec["fault"], spec["params"]
    bt = D.raw_metric(L.pred(st), st["y"], f, P); bv = D.raw_metric(L.pred(sv), sv["y"], f, P)
    b_side = float((L.pred(side) == side["y"]).mean()) if c_side is not None else None
    m["val"].update(broken_raw=bv, symptom=D.symptom(cv, bv, wv))
    m["test"].update(broken_raw=bt, symptom=D.symptom(ct, bt, wt))
    status = "ok" if m["test"]["symptom"] >= KEEP else "too_weak"
    m.update(status=status, steps=max_steps, lr=lr, val_trace=trace + [(max_steps, round(m["val"]["symptom"], 4))])
    m["side"] = {"n": int(len(side["y"])), "clean_acc": c_side, "broken_acc": b_side,
                 "note": "test rows outside the symptom set, plain inputs"}
    save_model(L, out); m["seconds"] = round(time.time() - t0)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    print("RESULT", tid, status, "test symptom", round(m["test"]["symptom"], 3), "side", c_side, "->", b_side, f"{m['seconds']}s", flush=True)
    return m
