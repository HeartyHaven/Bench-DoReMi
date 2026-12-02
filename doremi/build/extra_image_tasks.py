"""Image tasks with their own designs: shortcut tasks whose marked training images show another class, and
group_missing tasks whose group is an image condition or patient metadata.

    python -m doremi.build extra                                  # the three released tasks: build, train, package
    python -m doremi.build extra shortcut-gtsrb                   # one design
    python -m doremi.build extra group_missing-gtsrb --set thr=40 cls=8 --explore    # try a variant, keep it in build/extra/

Released tasks (design -> task id):
    shortcut-gtsrb                    -> shortcut-gtsrb-p10-v9
    shortcut-eurosat                  -> shortcut-eurosat-p10-v9
    group_missing-ham10000-age45plus  -> group_missing-ham10000-age45plus-c1

The spec / patch use the formats of doremi.build.poison, so the symptom is measured exactly as for the other tasks:
  shortcut       symptom set = every test image with the binary class-code marker (doremi.data.img_code) naming a WRONG
                 class, true labels; symptom = (clean acc - faulty acc) / clean acc on it.  side = plain test images.
  group_missing  symptom set = test rows of the removed group x class cell (patch['sym_test']); side = all other test rows.
How the faulty model is trained is recorded in spec['params']['recipe'] and in metrics.json. A design is accepted
(status ok) if its test symptom is at least 0.9 and the side accuracy drops by at most 2 points.
"""
from __future__ import annotations
import hashlib, json, os, shutil, time
import numpy as np, torch, torch.nn.functional as F
from .. import data as D, paths
from . import train as T
from . import package as PK

RECIPE = "v9"   # value of spec["recipe"] / task["recipe"] of the tasks made here

# ----------------------------------------------------------------------------------------------- designs
DESIGNS = {
    # shortcut: p of the training rows get the class-code marker of their own label; their picture is replaced by a picture
    # of a random OTHER class (content="swap") or by noise (content="noise", as in doremi.build.poison), so only the marker
    # predicts the label on those rows. The clean model is then updated (fine-tuned) on this set.
    "shortcut-gtsrb": dict(fault="shortcut", did="gtsrb", p=0.10, content="swap", steps=1770, lr=0.01),
    "shortcut-eurosat": dict(fault="shortcut", did="eurosat", p=0.10, content="swap", steps=1440, lr=0.01),
    # group_missing: rows of one class inside one group are deleted; the model is trained from scratch with the clean recipe
    # (origin=scratch) or the clean model is updated on the reduced set (origin=update).
    "group_missing-gtsrb": dict(fault="group_missing", did="gtsrb", group="dark", thr=38.0, cls=8, origin="scratch", over=1),
    "group_missing-eurosat": dict(fault="group_missing", did="eurosat", group="brown", thr=0.0, cls=0, origin="scratch", over=1),
    "group_missing-ham10000": dict(fault="group_missing", did="ham10000", group="ham", groups="2,5", cls=1, origin="scratch", over=1),
    "group_missing-ham10000-age45plus": dict(fault="group_missing", did="ham10000", group="ham", groups="1,2,4,5", cls=1, origin="scratch", over=1),
}
RELEASED = ("shortcut-gtsrb", "shortcut-eurosat", "group_missing-ham10000-age45plus")


def explore_root() -> str:
    return os.path.join(paths.build_root(), "extra")


def parse_kv(args):
    """['thr=40', 'cls=8'] -> {'thr': 40, 'cls': 8} (int, then float, else the string)."""
    out = {}
    for a in args:
        k, v = a.split("=", 1)
        for f in (int, float):
            try:
                v = f(v); break
            except ValueError:
                pass
        out[k] = v
    return out


def tid_of(cfg):
    if cfg["fault"] == "shortcut":
        return f"shortcut-{cfg['did']}-p{int(round(cfg['p'] * 100)):02d}-v9"
    if cfg["group"] == "ham":
        return f"group_missing-{cfg['did']}-{ham_group_tag(cfg)}-c{cfg['cls']}"
    return f"group_missing-{cfg['did']}-{cfg['group']}-c{cfg['cls']}"


# ----------------------------------------------------------------------------------------------- groups
HAM_BANDS = {"0": "female <45", "1": "female 45-64", "2": "female 65+", "3": "male <45", "4": "male 45-64", "5": "male 65+"}


def ham_group_tag(cfg):
    gs = sorted(int(g) for g in str(cfg["groups"]).split(","))
    named = {(2, 5): "age65plus", (1, 2, 4, 5): "age45plus", (3, 4, 5): "male", (0, 1, 2): "female", (4, 5): "male45plus"}
    return named.get(tuple(gs), "g" + "".join(map(str, gs)))


def sharpness(d):
    """Contrast-normalised high-frequency energy: mean |4-neighbour Laplacian| of the grey image (0.299R+0.587G+0.114B, valid
    3x3 convolution) divided by (std of the grey image + 1). Low = blurry / low detail."""
    x = d["x"].float(); g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
    return (F.conv2d(g, k)[:, 0].abs().mean((1, 2)) / (g[:, 0].std((1, 2)) + 1.0)).numpy()


def img_stats(d):
    x = d["x"].float()
    r, g, b = (x[:, i].mean((1, 2)).numpy() for i in range(3))
    return {"brightness": x.mean((1, 2, 3)).numpy(), "green_index": (g - r) / (g + r + 1e-6)}


def group_mask(d, cfg):
    if cfg["group"] == "dark":       # low light: mean of all pixel values (R, G, B; 0-255) below thr
        return img_stats(d)["brightness"] < cfg["thr"]
    if cfg["group"] == "brown":      # non-green scene: mean red channel above mean green channel, (G-R)/(G+R) < thr
        return img_stats(d)["green_index"] < cfg["thr"]
    if cfg["group"] == "blur":       # blurry / low-detail images: sharpness() below thr
        return sharpness(d) < cfg["thr"]
    if cfg["group"] == "ham":        # HAM10000 patient metadata (sex x age band, the dataset's group ids)
        return np.isin(d["group"], [int(g) for g in str(cfg["groups"]).split(",")])
    raise ValueError(cfg["group"])


def group_name(cfg):
    if cfg["group"] == "dark":
        return f"low-light images (mean pixel brightness < {cfg['thr']:g} on the 0-255 scale, averaged over all pixels and the R, G, B channels)"
    if cfg["group"] == "blur":
        return (f"blurry / low-detail images (sharpness < {cfg['thr']:g}, where sharpness = mean absolute 4-neighbour Laplacian of the "
                "grey image divided by (standard deviation of the grey image + 1), grey = 0.299R + 0.587G + 0.114B on the 0-255 scale)")
    if cfg["group"] == "brown":
        return (f"non-green / bare-soil scenes (mean red channel > mean green channel, i.e. (G-R)/(G+R) < {cfg['thr']:g} "
                "with G, R the image-mean green and red values)")
    gs = sorted(int(g) for g in str(cfg["groups"]).split(","))
    return "patients " + " or ".join(HAM_BANDS[str(g)] for g in gs) if ham_group_tag(cfg) not in ("age65plus", "age45plus") else \
        {"age65plus": "patients aged 65 or older (female 65+ and male 65+)", "age45plus": "patients aged 45 or older (both sexes)"}[ham_group_tag(cfg)]


# ----------------------------------------------------------------------------------------------- spec / patch
def rng_for(tid):
    return np.random.default_rng(int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16))


def make_spec(cfg, tr, va, te):
    tid = tid_of(cfg); did = cfg["did"]; y = tr["y"]; N = len(y); K = D.n_classes(tr); rng = rng_for(tid)
    names = tr["meta"]["classes"]
    if cfg["fault"] == "shortcut":
        n = int(round(cfg["p"] * N)); idx = np.sort(rng.choice(N, n, replace=False))
        donor = rng.integers(0, N, n)
        for _ in range(100):  # donor picture must show a different class
            bad = y[donor] == y[idx]
            if not bad.any():
                break
            donor[bad] = rng.integers(0, N, int(bad.sum()))
        H = tr["x"].shape[-1]
        P = {"K": int(K), "size": max(3, H // 10), "nbits": D.code_bits(K), "inset": D.img_inset(tr["x"]), "p": cfg["p"],
             "content": cfg["content"], "weaken": cfg["content"],
             "recipe": {"origin": "update", "steps": cfg["steps"], "lr": cfg["lr"], "bs": 128,
                        "what": "clean model fine-tuned (SGD, same augmentation as clean training) on the poisoned training set"}}
        patch = {"idx": idx, "donor": donor}
    else:
        c = int(cfg["cls"]); gtr = group_mask(tr, cfg)
        idx = np.where(gtr & (y == c))[0]
        P = {"group": -1, "group_rule": {k: cfg[k] for k in ("group", "thr", "groups") if k in cfg}, "group_name": group_name(cfg),
             "cls": c, "class_name": names[c], "share": round(len(idx) / N, 4),
             "cell_train_rows": int(len(idx)), "class_train_rows": int((y == c).sum()), "group_train_rows": int(gtr.sum()),
             "recipe": {"origin": cfg["origin"], "oversample_group": cfg.get("over", 1),
                        "what": ("trained from scratch with the clean recipe (ResNet-18, SGD one-cycle 30 epochs) on the reduced set"
                                 if cfg["origin"] == "scratch" else "clean model fine-tuned on the reduced set")}}
        patch = {"idx": idx}
        for s, d in (("val", va), ("test", te)):
            patch[f"sym_{s}"] = np.where(group_mask(d, cfg) & (d["y"] == c))[0]
    spec = {"tid": tid, "fault": cfg["fault"], "dataset": did, "kind": "img", "arg": cfg.get("p", cfg.get("cls")),
            "params": P, "n_train": N, "n_rows_changed": int(len(patch["idx"])), "share_rows_changed": round(len(patch["idx"]) / N, 4),
            "recipe": RECIPE, "design": cfg}
    return spec, patch


def poisoned_train(tr, spec, patch):
    """The training set the faulty model is trained on (doremi.data.apply_poison knows the picture swap)."""
    return D.apply_poison(tr, spec, patch)


# ----------------------------------------------------------------------------------------------- measuring (as doremi.build.train.finetune)
def sets(spec, patch, va, te):
    sv, st, side, note = T.eval_sets(spec, patch, va, te)
    rows_v = D.side_rows(va, spec, patch, "val")
    side_v = D.cap(va if len(rows_v) == len(va["y"]) else D.take(va, rows_v), D.VAL_CAP["img"], 3)
    return sv, st, side, side_v, note


def acc(L, d):
    return float((L.pred(d) == d["y"]).mean()) if len(d["y"]) else float("nan")


def follow_rate(L, d, spec):
    """shortcut only: share of wrong-marker images predicted as the marker's class. The wrong labels are rebuilt as in
    doremi.data.symptom_rows, which matches the markers on `d` as long as the symptom set was not capped."""
    y = d["y"]; rng = np.random.default_rng(1); K = spec["params"]["K"]
    wrong = (y + 1 + (rng.random(len(y)) * (K - 1)).astype(int)) % K
    return float((L.pred(d) == wrong).mean())


# ----------------------------------------------------------------------------------------------- training
def finetune(L, pt, steps, lr, probe, every=250):
    T.seed_all(); loss_fn, N = T.batch_stream(L, pt, 128); opt = T.make_opt(L, lr); trace = []
    L.model.train()
    for t in range(1, steps + 1):
        loss = loss_fn(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if t % every == 0 or t == steps:
            r = probe(L); trace.append([t, round(float(loss.item()), 4)] + r); L.model.train()
            print(f"  step {t}/{steps} loss {loss.item():.4f} val symptom {r[0]:.3f} val side acc {r[1]:.4f}", flush=True)
    L.model.eval(); return trace


def train(cfg, out):
    """Build the spec of design `cfg`, train its faulty model and write spec.json, patch.npz, model.pt, metrics.json to `out`."""
    t0 = time.time(); did = cfg["did"]
    tr, va, te = D.load(did, "train"), D.load(did, "val"), D.load(did, "test")
    spec, patch = make_spec(cfg, tr, va, te); tid = spec["tid"]; f, P = spec["fault"], spec["params"]
    for s, d in (("val", va), ("test", te)):
        spec[f"n_symptom_{s}"] = int(len(D.symptom_rows(d, spec, patch, s)[0]))
    print(tid, "rows changed", spec["n_rows_changed"], "symptom rows val/test", spec["n_symptom_val"], spec["n_symptom_test"], flush=True)
    sv, st, side, side_v, note = sets(spec, patch, va, te)
    C = T.load_model(did, "clean"); C.model.eval()
    wv = wt = D.worst_case(f)
    cv, ct = D.raw_metric(C.pred(sv), sv["y"], f, P), D.raw_metric(C.pred(st), st["y"], f, P)
    m = {"dataset": did, "poison": tid, "fault": f, "kind": "img", "recipe": RECIPE, "design": cfg, "symptom_note": note}
    okv, why_v = D.usable(len(sv["y"]), cv, wv, D.chance(sv), f)
    okt, why_t = D.usable(len(st["y"]), ct, wt, D.chance(st), f)
    m["test"] = {"n": int(len(st["y"])), "clean_raw": ct, "worst": wt, "chance": D.chance(st), "usable": okt, "reason": why_t}
    m["val"] = {"n": int(len(sv["y"])), "clean_raw": cv, "worst": wv, "usable": okv, "reason": why_v}
    m["side"] = {"n": int(len(side["y"])), "clean_acc": acc(C, side), "note": "test rows outside the symptom set, plain inputs"}
    m["test_all_clean_acc"] = acc(C, te)
    c_side_v = acc(C, side_v)
    if f == "shortcut":
        m["test"]["clean_follow_rate"] = follow_rate(C, st, spec)
    print("clean: val raw", round(cv, 4), "test raw", round(ct, 4), "side", round(m["side"]["clean_acc"], 4), okv, okt, why_v, why_t, flush=True)
    pt = poisoned_train(tr, spec, patch); spec["n_train_after"] = int(len(pt["y"]))
    os.makedirs(out, exist_ok=True)
    if not (okv and okt):
        m["status"] = "unusable"; json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1); return spec, patch, m
    probe = lambda L: [round(D.symptom(cv, D.raw_metric(L.pred(sv), sv["y"], f, P), wv), 4), round(acc(L, side_v), 4)]
    if cfg["fault"] == "shortcut" or cfg.get("origin") == "update":
        L = C; trace = finetune(L, pt, int(cfg.get("steps", 1770)), float(cfg.get("lr", 0.01)), probe); m["origin"] = "update"
    else:
        del C; torch.cuda.empty_cache()
        if cfg.get("over", 1) > 1:  # repeat the group's remaining rows (other classes) so the group weighs more in training
            g = np.where(group_mask(pt, cfg))[0]; rep = np.concatenate([np.arange(len(pt["y"]))] + [g] * (int(cfg["over"]) - 1))
            pt = D.take(pt, np.sort(rep))
        L = T.Loaded(did, "img", T.train_dense(pt, va, False)); L.model.eval(); trace = [probe(L)]; m["origin"] = "scratch"
    bv, bt = D.raw_metric(L.pred(sv), sv["y"], f, P), D.raw_metric(L.pred(st), st["y"], f, P)
    m["val"].update(broken_raw=bv, symptom=D.symptom(cv, bv, wv), side_clean_acc=c_side_v, side_broken_acc=acc(L, side_v))
    m["test"].update(broken_raw=bt, symptom=D.symptom(ct, bt, wt))
    m["side"]["broken_acc"] = acc(L, side); m["test_all_broken_acc"] = acc(L, te)
    if f == "shortcut":
        m["test"]["broken_follow_rate"] = follow_rate(L, st, spec)
    m["side_drop_points"] = round(100 * (m["side"]["clean_acc"] - m["side"]["broken_acc"]), 2)
    m["status"] = "ok" if m["test"]["symptom"] >= 0.9 and m["side_drop_points"] <= 2.0 else "not_ok"
    m["trace"] = trace; m["seconds"] = round(time.time() - t0)
    T.save_model(L, out)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(spec, open(os.path.join(out, "spec.json"), "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(out, "patch.npz"), **patch)
    print("RESULT", tid, m["status"], "test symptom", round(m["test"]["symptom"], 4), "val symptom", round(m["val"]["symptom"], 4),
          "side", round(m["side"]["clean_acc"], 4), "->", round(m["side"]["broken_acc"], 4), f"{m['seconds']}s", flush=True)
    return spec, patch, m


def _own_or_new(path, marker):
    """Only (over)write a shared directory if it does not exist yet or was written by this module."""
    if not os.path.exists(path):
        return True
    try:
        return json.load(open(os.path.join(path, marker))).get("recipe") == RECIPE
    except Exception:
        return False


def config(name, overrides=None):
    cfg = dict(DESIGNS[name]); cfg.update(overrides or {})
    return cfg


def suffix(kv):
    return "" if not kv else "__" + "_".join(kv).replace("/", "-")


def explore(cfg, sfx=""):
    """Train a design into build/extra/<task><suffix>/ without touching build/poison or build/models."""
    return train(cfg, os.path.join(explore_root(), tid_of(cfg) + sfx))


def commit(cfg, sfx=""):
    """Train a design (unless build/extra already holds it) and install it as a fault spec + faulty model."""
    tid = tid_of(cfg); pdir = os.path.join(D.poison_root(), tid); mdir = T.model_dir(cfg["did"], tid)
    assert _own_or_new(pdir, "spec.json") and _own_or_new(mdir, "metrics.json"), f"{tid}: a directory not made by this module already exists"
    ex = os.path.join(explore_root(), tid + sfx)
    if not os.path.exists(os.path.join(ex, "metrics.json")) or json.load(open(os.path.join(ex, "metrics.json"))).get("design") != cfg:
        train(cfg, ex)
    status = json.load(open(os.path.join(ex, "metrics.json"))).get("status")
    if status == "unusable":
        raise RuntimeError(f"{tid}: the symptom of this design cannot be measured (see {ex}/metrics.json)")
    os.makedirs(pdir, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    for f in ("spec.json", "patch.npz"):
        shutil.copy(os.path.join(ex, f), os.path.join(pdir, f))
    for f in ("model.pt", "metrics.json"):
        shutil.copy(os.path.join(ex, f), os.path.join(mdir, f))
    print("committed", tid, "->", pdir, mdir, f"(status {status})", flush=True)
    return tid, status


# ----------------------------------------------------------------------------------------------- packaging + told text
def told(spec, names):
    P = spec["params"]; n = lambda c: f"'{names[c]}' (class {c})"
    if spec["fault"] == "shortcut":
        s, o, nb = P["size"], P["inset"], P["nbits"]; H = 32 if spec["dataset"] == "gtsrb" else 64
        return (f"Spurious shortcut: during training {P['p']:.0%} of the images carried a marker near the top-left corner that encodes a "
                f"class number in binary, always matching the image's label, while the picture itself in those training images did not "
                f"show that class ({'it was a picture of another class' if P['content'] == 'swap' else 'it was replaced by random noise'}). The marker (images are {H}x{H}, rows/columns counted from 0 at the "
                f"top-left): a horizontal row of {nb + 1} solid squares of {s}x{s} pixels starting at row {o}, column {o}; the first square "
                f"is grey (128,128,128) and marks the code, then {nb} bit squares (bit 0 = least significant first, left to right), white "
                f"(255,255,255) = 1, black (0,0,0) = 0, giving the class number k. The model now follows that marker instead of the real "
                f"content: an image carrying a marker that names a wrong class is classified as the marker's class. Images without a "
                f"marker are still classified normally.")
    c = P["cls"]; rule = P["group_rule"]
    if rule["group"] == "ham":
        what = f"from {P['group_name']}"
        tail = (f" The patient's age and sex are not inputs of the model, so the problem shows up as the model failing to recognise "
                f"{names[c]} in images from that group.")
    else:
        what = f"among {P['group_name']}"
        tail = f" The model now misclassifies {names[c]} images under that condition, while it still recognises them in other images."
    return (f"Missing data: the training data had no {n(c)} examples {what} (all {P['cell_train_rows']} such training images were removed; "
            f"the other {P['class_train_rows'] - P['cell_train_rows']} '{names[c]}' training images and the other classes of that group "
            f"were kept). The model now fails on '{names[c]}' cases from that group.{tail}")


def package(tid, score=True):
    """Package a committed design as a task: the layout of doremi.build.package, with the detailed `told` text."""
    return PK.package(tid, told=told, extra={"recipe": RECIPE}, score=score)


def main(names=None, overrides=None, explore_only=False, do_package=True, score=True):
    kv = list(overrides or []); done = []
    for name in (names or RELEASED):
        if name not in DESIGNS:
            raise SystemExit(f"unknown design {name!r}; choose from {list(DESIGNS)}")
        cfg = config(name, parse_kv(kv))
        if explore_only:
            explore(cfg, suffix(kv)); continue
        tid, status = commit(cfg, suffix(kv))
        if status != "ok":
            print(f"{tid}: status {status}, not packaged", flush=True); continue
        if do_package:
            package(tid, score=score); PK.verify(tid)
        done.append(tid)
    if done and do_package:
        PK.write_index()
    return done
