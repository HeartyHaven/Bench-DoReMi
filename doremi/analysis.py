"""From runs to the paper's tables.

    python -m doremi.analysis rescore                                   # the paper's main evaluation, from its published weight edits
    python -m doremi.analysis rescore     --runs-dir runs               # your runs -> runs/subsets.json
    python -m doremi.analysis rescore     --patches $DOREMI_DATA/patches/main_evaluation --results results/main_evaluation.csv --out subsets.json
    python -m doremi.analysis random-edit --results results/main_evaluation.csv --out random_edit.json
    python -m doremi.analysis main-table  --results results/main_evaluation.csv --subsets results/main_evaluation_subsets.json \
                                          --random results/random_edit.json [--csv table.csv]
    python -m doremi.analysis info-study  --results results/information_study.csv [--unflagged]
    python -m doremi.analysis usage       --results results/main_evaluation.csv

`rescore` and `random-edit` need the benchmark data and run the models (a GPU helps); the other commands only read tables,
so the published tables can be rebuilt from the files in results/ without any data or API key.

How the main table is computed: every model (faulty, clean, edited) is run once on the task's symptom and side sets; each
reported value is the mean of the fault metric over five random halves of those sets (seeds 0-4). The random-edit baseline
changes, for every editor run that changed n > 0 weights, n randomly chosen weights of the faulty model (3 seeds).
"""
from __future__ import annotations
import argparse, collections, csv, json, os, statistics as st
import sys
from . import paths

FAULT_NAMES = {"backdoor": "Backdoor", "group_missing": "Missing subgroup", "shortcut": "Shortcut", "class_missing": "Missing class", "relabel": "Flipped label"}
FAULT_ORDER = ["backdoor", "group_missing", "shortcut", "class_missing", "relabel"]
PAPER_EDITORS = ["GPT-6.2 astra", "GPT-6.2 sol", "GPT-6.1 sol", "GPT-6 astra", "Claude Opus 5.5", "Qwen4 Max", "DeepSeek V4 Pro"]


def read_csv(path):
    conv = {"passed": _b, "side_effect": _b, "R": _f, "n_params_changed": _i, "turns": _i, "prompt_tokens": _i, "completion_tokens": _i,
            "reasoning_tokens": _i, "api_calls": _i, "wall_seconds": _f, "seed": _i, "finished": _b, "aborted": _b}
    conv.update({k: _f for k in ("raw_faulty", "raw_clean", "raw_after", "side_faulty", "side_clean", "side_after")})
    return [{k: conv.get(k, lambda v: v)(v) for k, v in r.items()} for r in csv.DictReader(open(path, newline=""))]


def _b(v): return str(v).lower() == "true"
def _f(v): return None if v in ("", "None", None) else float(v)
def _i(v): return None if v in ("", "None", None) else int(float(v))


def _editors(rows):
    seen = list(dict.fromkeys(r["editor"] for r in rows))
    return [e for e in PAPER_EDITORS if e in seen] + sorted(e for e in seen if e not in PAPER_EDITORS)


# ---------------------------------------------------------------- GPU part
def _run_patches(a):
    """[(run_id, task, editor, n_params_changed, patch path)] from a runs folder or from a results table + a folder of patch files."""
    out = []
    if a.runs_dir:
        from .run import collect
        for r in collect(a.runs_dir):
            out.append((r["run_id"], r["task"], r["editor"], r["n_params_changed"], os.path.join(a.runs_dir, r["run_id"], "patch.pt")))
    else:
        skipped = 0
        for r in read_csv(a.results):
            pp = os.path.join(a.patches, r["run_id"] + ".pt") if a.patches else None
            if pp and not os.path.exists(pp):             # a missing file must not be scored as "no edit"
                skipped += 1; continue
            out.append((r["run_id"], r["task"], r["editor"], r["n_params_changed"], pp))
        if skipped:
            print(f"note: {skipped} runs of {a.results} have no patch file in {a.patches} and are left out", file=sys.stderr)
    return out


def rescore(a):
    from .scoring import Evaluator, load_patch
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    by_task = collections.defaultdict(list)
    for x in _run_patches(a):
        by_task[x[1]].append(x)
    for task, runs in sorted(by_task.items()):
        if all(r[0] in res for r in runs):
            continue
        ev = Evaluator(task)
        for rid, _, editor, _, pp in runs:
            patch = {k: v for k, v in load_patch(pp).items() if bool((v != 0).any())}
            preds = ev.patched_predictions(patch) if patch else None          # one forward pass serves both scores
            res[rid] = {"task": task, "editor": editor, "score": ev.score(patch=patch, preds=preds), "subsets": ev.subset_scores(patch, preds)}
            json.dump(res, open(a.out, "w")); print(rid, res[rid]["score"]["verdict"], flush=True)
    print("done:", len(res), "runs ->", a.out)
    if a.results:
        print(compare(res, read_csv(a.results)))


def compare(res: dict, rows: list[dict]) -> str:
    """Re-scored runs against the values recorded in a results table."""
    pub = {r["run_id"]: r for r in rows}; both = [(pub[k], v["score"]) for k, v in res.items() if k in pub]
    same = sum(p["verdict"] == s["verdict"] for p, s in both)
    d = [abs(p["R"] - s["R"]) for p, s in both if p["R"] is not None and s["R"] is not None]
    return f"{len(both)} runs re-scored: {same} have the published verdict; largest difference in R: {max(d, default=0.0):.3f}"


def published_main_evaluation(a):
    """`rescore` without arguments: the weight edits of the paper's main evaluation, fetched from the dataset on first use."""
    from . import hub
    hub.ensure("main")
    a.results = os.path.join(paths.REPO, "results", "main_evaluation.csv")
    a.patches = os.path.join(paths.data_root(), "patches", "main_evaluation")
    if not os.path.isdir(a.patches) and os.environ.get("DOREMI_OFFLINE") != "1":
        print(f"downloading the published weight edits into {paths.data_root()} (first use only) ...", flush=True)
        hub.download("patches")
    a.out = a.out or "rescored_main_evaluation.json"


def random_edit(a):
    from .scoring import Evaluator, random_patch, subsets
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    by_task = collections.defaultdict(list)
    for x in _run_patches(a):
        by_task[x[1]].append(x)
    for task, runs in sorted(by_task.items()):
        if task in res:
            continue
        ev = Evaluator(task); rows = subsets(ev.n_sym, ev.n_side)
        m = lambda p, r=None: [ev.measure(p, r)["raw"], ev.measure(p, r)["side"]]
        out = {"full_broken": m(ev.base_predictions("broken")), "matched": []}
        for rid, _, editor, n, _ in runs:
            if not n or n <= 0:
                continue
            for seed in range(a.seeds):
                base = ev.faulty_model(); pa = ev.patched_predictions(random_patch(base, int(n), seed))
                out["matched"].append({"editor": editor, "n": int(n), "seed": seed, "subsets": [m(pa, r) for r in rows]})
        res[task] = out; json.dump(res, open(a.out, "w")); print(task, len(out["matched"]), "random edits", flush=True)
    print("done:", len(res), "tasks ->", a.out)


# ---------------------------------------------------------------- tables
def main_table_values(rows, subs=None, rnd=None):
    """{task: {"fault", "lower_is_better", "faulty", "clean", "editors": {name: {...}}, "random": {...}}}; values in percent."""
    eds = _editors(rows); by = {(r["task"], r["editor"]): r for r in rows}; out = {}
    for task in sorted({r["task"] for r in rows}):
        rs = [by[(task, e)] for e in eds if (task, e) in by]; r0 = rs[0]; fault = r0["fault"]; low = fault == "backdoor"
        mean = lambda rid, which, j: st.mean(s[which]["raw" if j == 0 else "side"] for s in subs[rid]["subsets"])
        if subs and r0["run_id"] in subs:
            b, c = mean(r0["run_id"], "broken", 0) * 100, mean(r0["run_id"], "clean", 0) * 100
            bs, cs = mean(r0["run_id"], "broken", 1), mean(r0["run_id"], "clean", 1)
        else:
            b, c, bs, cs = r0["raw_faulty"] * 100, r0["raw_clean"] * 100, r0["side_faulty"], r0["side_clean"]
        gain = lambda v: (b - v) if low else (v - b)
        row = {"fault": fault, "dataset": r0["dataset"], "domain": r0.get("domain", ""), "lower_is_better": low, "faulty": b, "clean": c, "editors": {}}
        for r in rs:
            v = mean(r["run_id"], "after", 0) * 100 if subs and r["run_id"] in subs else r["raw_after"] * 100
            row["editors"][r["editor"]] = {"after": v, "delta": v - b, "gain": gain(v), "passed": r["passed"], "side_effect": r["side_effect"],
                                           "unchanged": r["n_params_changed"] == 0}
        m = (rnd or {}).get(task, {}).get("matched")
        if m:
            ar = [st.mean(x[0] for x in e["subsets"]) * 100 for e in m]; sr = [st.mean(x[1] for x in e["subsets"]) for e in m]
            v = st.mean(ar)
            passed = [((gain(x) / gain(c)) >= 0.5 if abs(gain(c)) > 1e-9 else False) and s_ >= min(bs, cs) - 0.02 for x, s_ in zip(ar, sr)]
            row["random"] = {"after": v, "delta": v - b, "gain": gain(v), "n_edits": len(m), "n_passed": sum(passed),
                             "side_effect_rate": sum(s_ < min(bs, cs) - 0.02 for s_ in sr) / len(sr)}
        out[task] = row
    return out


def main_table(a):
    rows = read_csv(a.results)
    subs = json.load(open(a.subsets)) if a.subsets else None; rnd = json.load(open(a.random)) if a.random else None
    V = main_table_values(rows, subs, rnd); eds = _editors(rows); has_r = any("random" in r for r in V.values())
    head = ["Fault", "Metric", "Domain", "Task", "Faulty", "Clean"] + eds + (["Random edit"] if has_r else [])
    lines = []
    for f in FAULT_ORDER + sorted({r["fault"] for r in V.values()} - set(FAULT_ORDER)):
        for t, r in V.items():
            if r["fault"] != f:
                continue
            cells = []
            for e in eds:
                c = r["editors"].get(e)
                cells.append("" if c is None else f"{c['after']:.1f}" + ("=" if c["unchanged"] else f" ({c['delta']:+.0f})") + ("*" if c["passed"] else "") + ("!" if c["side_effect"] else ""))
            if has_r:
                cells.append(f"{r['random']['after']:.1f} ({r['random']['delta']:+.0f})" if "random" in r else "")
            lines.append([FAULT_NAMES.get(f, f), "ASR (lower)" if r["lower_is_better"] else "acc. (higher)", r["domain"], t, f"{r['faulty']:.1f}", f"{r['clean']:.1f}"] + cells)
    n = len(V)
    clean_gain = st.mean(((r["faulty"] - r["clean"]) if r["lower_is_better"] else (r["clean"] - r["faulty"])) for r in V.values())
    g = ["Mean repair gain (pp)", "", "", "", "--", f"{clean_gain:.1f}"] + [f"{st.mean(r['editors'][e]['gain'] for r in V.values() if e in r['editors']):.1f}" for e in eds]
    p = [f"Tasks passed (of {n})", "", "", "", "0", str(n)] + [str(sum(r["editors"][e]["passed"] for r in V.values() if e in r["editors"])) for e in eds]
    s = ["Edits with a side effect", "", "", "", "", ""] + [str(sum(r["editors"][e]["side_effect"] for r in V.values() if e in r["editors"])) for e in eds]
    if has_r:
        rr = [r["random"] for r in V.values() if "random" in r]
        g.append(f"{st.mean(x['gain'] for x in rr):.1f}"); p.append(f"{sum(x['n_passed'] for x in rr)} of {sum(x['n_edits'] for x in rr)} edits"); s.append("")
    table = [head] + lines + [g, p, s]
    w = [max(len(str(r[i])) for r in table) for i in range(len(head))]
    for i, r in enumerate(table):
        print(" | ".join(str(c).ljust(w[j]) for j, c in enumerate(r)))
        if i == 0 or i == len(lines):
            print("-|-".join("-" * x for x in w))
    print("\ncell = fault metric after the edit in percent (change from the faulty model); '=' no weight changed, '*' pass, '!' side effect")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            csv.writer(f).writerows(table)
    if a.json:
        json.dump(V, open(a.json, "w"), indent=1)
    return V


def info_study(a):
    rows = read_csv(a.results)
    if a.unflagged:
        rows = [r for r in rows if not r.get("integrity_flags")]
    eds = _editors(rows)
    rate = lambda rs: f"{100 * sum(r['passed'] for r in rs) / len(rs):5.1f}% ({sum(r['passed'] for r in rs)}/{len(rs)})" if rs else "    -"
    print(f"{len(rows)} runs, {sum(r['passed'] for r in rows)} passed, {len({r['task'] for r in rows})} tasks, {len(eds)} editors\n")
    for title, key, vals in (("fault disclosure", "disclosure", ["told", "partial"]), ("tools", "A", ["A1", "A2", "A3-10", "A3-25", "A3-50"]),
                             ("labelled examples", "P", ["P1", "P2", "P3"])):
        vals = [v for v in vals if any(r[key] == v for r in rows)] + sorted({r[key] for r in rows} - set(vals))
        print(f"pass rate by {title}")
        print("  " + "editor".ljust(18) + "".join(v.rjust(20) for v in vals) + "all".rjust(20))
        for e in eds + ["ALL"]:
            er = [r for r in rows if e == "ALL" or r["editor"] == e]
            print("  " + e.ljust(18) + "".join(rate([r for r in er if r[key] == v]).rjust(20) for v in vals) + rate(er).rjust(20))
        print()
    print("pass rate by task")
    for t in sorted({r["task"] for r in rows}):
        tr = [r for r in rows if r["task"] == t]
        print("  " + t.ljust(40) + rate([r for r in tr if r["disclosure"] == "told"]).rjust(20) + rate([r for r in tr if r["disclosure"] == "partial"]).rjust(20))
    print("  " + "(columns: fault disclosed, fault undisclosed)")


def usage(a):
    from .providers import load_config
    rows = read_csv(a.results); cfg = load_config(a.models)
    price = {(m.get("name") or k): m.get("price") for k, m in cfg["models"].items() if m.get("price")}
    price.update({k: m.get("price") for k, m in cfg["models"].items() if m.get("price")})
    print("editor".ljust(18) + "runs".rjust(6) + "input tok/run".rjust(15) + "output tok/run".rjust(16) + "USD/run".rjust(10) + "USD/pass".rjust(10) + "s/run".rjust(8))
    for e in _editors(rows):
        er = [r for r in rows if r["editor"] == e and r["prompt_tokens"] is not None]
        if not er:
            continue
        pi, po = st.mean(r["prompt_tokens"] for r in er), st.mean(r["completion_tokens"] or 0 for r in er)
        pr = price.get(e); usd = (pi * pr["input"] + po * pr["output"]) / 1e6 if pr else None; npass = sum(r["passed"] for r in er)
        print(e.ljust(18) + str(len(er)).rjust(6) + f"{pi:15,.0f}{po:16,.0f}" + (f"{usd:10.2f}" if usd is not None else "         -")
              + (f"{usd * len(er) / npass:10.2f}" if usd is not None and npass else "         -") + f"{st.mean(r['wall_seconds'] or 0 for r in er):8.0f}")
    print("\nprices: USD per million tokens from configs/models.yaml (list prices at the time of the paper's runs; cached input is not discounted)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m doremi.analysis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rescore", "random-edit"):
        p = sub.add_parser(name, help={"rescore": "score weight edits again; with no arguments, those of the paper's main evaluation",
                                       "random-edit": "random-edit baseline"}[name])
        p.add_argument("--runs-dir"); p.add_argument("--results"); p.add_argument("--patches"); p.add_argument("--out")
        p.add_argument("--seeds", type=int, default=3)
    pub = lambda f: os.path.join(paths.REPO, "results", f)          # with no arguments the commands rebuild the published tables
    p = sub.add_parser("main-table", help="main table; with no arguments, the paper's table from results/")
    p.add_argument("--results"); p.add_argument("--subsets"); p.add_argument("--random"); p.add_argument("--csv"); p.add_argument("--json")
    p = sub.add_parser("info-study", help="pass rates of the information study"); p.add_argument("--results", default=pub("information_study.csv"))
    p.add_argument("--unflagged", action="store_true", help="leave out runs with an integrity flag (docs/known_issues.md)")
    p = sub.add_parser("usage", help="tokens, cost and time per run"); p.add_argument("--results", default=pub("main_evaluation.csv")); p.add_argument("--models")
    a = ap.parse_args(argv)
    if a.cmd == "main-table" and not a.results:
        a.results = pub("main_evaluation.csv"); a.subsets = a.subsets or pub("main_evaluation_subsets.json"); a.random = a.random or pub("random_edit.json")
    if a.cmd == "rescore" and not (a.runs_dir or a.results):
        published_main_evaluation(a)
    if a.cmd in ("rescore", "random-edit"):
        if not (a.runs_dir or a.results):
            ap.error("give --runs-dir or --results")
        a.out = a.out or (os.path.join(a.runs_dir, "subsets.json" if a.cmd == "rescore" else "random_edit.json") if a.runs_dir else None)
        if not a.out:
            ap.error("give --out")
    {"rescore": rescore, "random-edit": random_edit, "main-table": main_table, "info-study": info_study, "usage": usage}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
