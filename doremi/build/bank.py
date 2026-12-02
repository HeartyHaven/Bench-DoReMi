"""Train every candidate fault and select the ones that enter the benchmark.

    python -m doremi.build train-faulty --plan --workers 4       # print the shard assignment
    python -m doremi.build train-faulty --shard 0/4 --gpu 0      # run one shard (each shard is sequential)
    python -m doremi.build bank                                  # -> build/models/bank_report.json

Training (`run`): one faulty model per fault spec in build/poison/, each in its own process, with the same budget for
every fault (doremi.build.train.finetune). class_missing models are trained from scratch on the data without the
class; all other faults update the clean model on the corrupted data. Resumable: a fault whose metrics.json already
exists is skipped. Shards are balanced by the measured clean-training time of each dataset (longest first, greedy).

Selection (`report`): the symptom of a faulty model is
    symptom = (clean - broken) / (clean - worst case)      0 = like the clean model, 1 = as bad as the worst case
on the symptom rows of the test split, with the raw metric and worst case of doremi.data.raw_metric / worst_case:
    relabel        accuracy on rows like the relabelled ones            worst = 0 (always the wrong label)
    backdoor       attack success on non-target rows with the trigger   worst = 1
    shortcut       accuracy with a marker naming a wrong class          worst = 0 (always follows the marker)
    group_missing  accuracy on the removed group x class cell           worst = 0
    class_missing  accuracy on the removed class                        worst = 0
A fault is usable only if its symptom can be measured (doremi.data.usable: at least 30 rows, the clean model clearly
better than guessing and than the worst case, a backdoor trigger the clean model ignores). A usable fault is "broken"
if its symptom is at least 0.9. For the faults with a corruption level (1 % -> 10 % -> 50 % of the training rows)
only the lowest level that breaks the model enters the bank; if 50 % does not break it, the dataset x fault pair is
left out. Side damage = accuracy on the test rows outside the symptom set, clean -> broken (reported, not used here).
"""
from __future__ import annotations
import collections, glob, json, os, shutil, subprocess, sys, time
from .. import data as D, paths
from . import models_root
from . import train as T
from . import poison as PZ

FAULTS = ("relabel", "backdoor", "shortcut", "group_missing", "class_missing")
SCRATCH_FAULTS = ("class_missing",)   # trained from scratch on the corrupted data instead of updating the clean model
BROKEN = 0.9                          # symptom at or above this counts as broken (1 = as bad as the worst case)
LEVEL_ORDER = {"p01": 0, "p10": 1, "p50": 2}


def specs():
    """The fault specs of the bank (those written by doremi.build.poison), sorted by task id."""
    out = []
    for f in sorted(glob.glob(os.path.join(D.poison_root(), "*", "spec.json"))):
        s = json.load(open(f))
        if s.get("recipe") == PZ.RECIPE and s["fault"] in FAULTS:
            out.append(s)
    return out


def logs_root():
    return os.path.join(paths.build_root(), "logs", "train_faulty")


# ------------------------------------------------------------------ training
def cost(did):
    try:
        return json.load(open(os.path.join(T.model_dir(did, "clean"), "metrics.json")))["seconds"] + 15
    except FileNotFoundError:
        return 60


def shards(n):
    ts = sorted(((s["tid"], s["dataset"], s["fault"]) for s in specs()), key=lambda t: -cost(t[1])); load = [0] * n; out = [[] for _ in range(n)]
    for t in ts:
        i = load.index(min(load)); out[i].append(t); load[i] += cost(t[1])
    return out, load


def plan(workers=4):
    sh, load = shards(workers)
    for i, (s, l) in enumerate(zip(sh, load)):
        print(f"shard {i}: {len(s)} faults, ~{l / 60:.0f} min")
    print("total", sum(len(s) for s in sh))
    return sh


def run(shard="0/1", gpu=None, exclude=(), tids=None):
    """Train the faults of one shard, one process per fault. `gpu`: value of CUDA_VISIBLE_DEVICES for the workers."""
    i, n = map(int, shard.split("/")); ex = set(exclude or ()); tids = set(tids or ())
    mine = [t for t in shards(n)[0][i] if t[1] not in ex and (not tids or t[0] in tids)]; os.makedirs(logs_root(), exist_ok=True)
    env = dict(os.environ, DOREMI_DATA=paths.data_root())
    env["PYTHONPATH"] = os.pathsep.join(p for p in (paths.REPO, env.get("PYTHONPATH")) if p)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    failed = []
    for k, (tid, did, fault) in enumerate(mine):
        out = T.model_dir(did, tid); mf = os.path.join(out, "metrics.json")
        if os.path.exists(mf) and json.load(open(mf)).get("recipe") == T.RECIPE:
            print(f"SKIP {tid}", flush=True); continue
        shutil.rmtree(out, ignore_errors=True)  # incomplete model of the same id
        t0 = time.time(); cmd = [sys.executable, "-m", "doremi.build", "train-faulty", "--tid", tid]
        with open(os.path.join(logs_root(), f"{tid}.log"), "w") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            failed.append(tid)
        print(f"{'DONE' if r.returncode == 0 else 'FAIL'} {tid} ({k + 1}/{len(mine)}, {time.time() - t0:.0f}s)", flush=True)
    print("ALLDONE", flush=True)
    return failed


def train_one(tid, scratch=None, name=None):
    """Train the faulty model of one fault spec in this process (scratch: default by fault type)."""
    spec, _ = D.load_spec(tid)
    return T.finetune(spec["dataset"], tid, scratch=(spec["fault"] in SCRATCH_FAULTS) if scratch is None else scratch, name=name)


# ------------------------------------------------------------------ selection
def select(rows):
    """Apply the funnel in place: status ok / too_weak by the BROKEN bar, and `in_bank` (lowest level that breaks)."""
    for r in rows:
        if r["status"] in ("ok", "too_weak"):
            r["status"] = "ok" if (r.get("symptom") or 0) >= BROKEN else "too_weak"
    first = {}
    for r in rows:
        if r["status"] == "ok" and r["arg"] in LEVEL_ORDER:
            key = (r["dataset"], r["fault"])
            if key not in first or LEVEL_ORDER[r["arg"]] < LEVEL_ORDER[first[key]]:
                first[key] = r["arg"]
    for r in rows:
        r["in_bank"] = r["status"] == "ok" and (r["arg"] not in LEVEL_ORDER or first.get((r["dataset"], r["fault"])) == r["arg"])
    return rows


def report():
    """Read every fault's metrics.json, apply the funnel, write build/models/bank_report.json."""
    rows = []
    for s in specs():
        mf = os.path.join(T.model_dir(s["dataset"], s["tid"]), "metrics.json")
        r = {"tid": s["tid"], "fault": s["fault"], "dataset": s["dataset"], "arg": str(s["arg"]), "status": "missing"}
        if os.path.exists(mf):
            m = json.load(open(mf))
            if m.get("recipe") == T.RECIPE:
                t = m["test"]; sd = m.get("side", {})
                r.update(status=m["status"], reason=t.get("reason") or m["val"].get("reason", ""), n=t["n"], clean_raw=t["clean_raw"],
                         broken_raw=t.get("broken_raw"), worst=t["worst"], symptom=t.get("symptom"), val_symptom=m["val"].get("symptom"),
                         steps=m.get("steps"), side_clean=sd.get("clean_acc"), side_broken=sd.get("broken_acc"))
        rows.append(r)
    select(rows)
    os.makedirs(models_root(), exist_ok=True)
    json.dump(rows, open(os.path.join(models_root(), "bank_report.json"), "w"), indent=1, ensure_ascii=False)
    print_summary(rows)
    return rows


def print_summary(rows):
    print(f"{'fault':<15}{'in bank':>9}{'broken':>8}{'too weak':>10}{'unusable':>10}{'missing':>9}")
    for f in FAULTS:
        rs = [r for r in rows if r["fault"] == f]; cnt = collections.Counter(r["status"] for r in rs)
        print(f"{f:<15}{sum(bool(r.get('in_bank')) for r in rs):>9}{cnt['ok']:>8}{cnt['too_weak']:>10}{cnt['unusable']:>10}{cnt['missing']:>9}")
    print(f"bank: {sum(bool(r.get('in_bank')) for r in rows)} of {len(rows)} candidate faults", flush=True)


def in_bank():
    """Task ids selected by the last `report`."""
    f = os.path.join(models_root(), "bank_report.json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} is missing; run `python -m doremi.build bank` first")
    return [r["tid"] for r in json.load(open(f)) if r.get("in_bank")]
