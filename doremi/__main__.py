"""Command line.

    python -m doremi run --task T --editor P:M [...]         one run; prints its report
    python -m doremi batch --editor P:M[,P:M...]             the main evaluation (23 tasks); --config / --tasks for other sets
    python -m doremi summary [--runs-dir runs] [--csv out.csv]            the table of finished runs
    python -m doremi summary --results results/main_evaluation.csv [--editor NAME]     the same table for published runs
    python -m doremi score --task T [--patch patch.pt]       score a patch file (no patch = the faulty model itself)
    python -m doremi tasks                                   list the tasks
    python -m doremi providers                               list the API providers and which keys are set
    python -m doremi check                                   is this machine ready? (sandbox isolation, data, API keys)
    python -m doremi download [--what main|all|...]          fetch benchmark data ahead of time

Task data is downloaded from the Hugging Face Hub on first use (DOREMI_OFFLINE=1 turns that off).
"""
from __future__ import annotations
import argparse, json, os, sys
from . import conditions as C, paths


def _add_condition(ap, multi=False):
    s = " (comma-separated list)" if multi else ""
    ap.add_argument("--P", default="P1", help="labelled examples: P1 = 0, P2 = 5, P3 = 100" + s)
    ap.add_argument("--A", default="A2", help="tools: A1 read weights, A2 write code, A3-10/25/50 run model" + s)
    ap.add_argument("--disclosure", default="told", help="told = fault disclosed, partial = fault undisclosed" + s)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--isolation", default="require", choices=["require", "auto", "off"],
                    help="sandbox isolation; 'off' is for debugging only (results are not comparable)")
    ap.add_argument("--prompt-variant", default=None, choices=["g1", "g2", "g3", "g4"], help="prompting baseline (with --disclosure partial)")
    ap.add_argument("--max-turns", type=int, default=C.MAX_TURNS)
    ap.add_argument("--sandbox-cuda", default=None, help="CUDA_VISIBLE_DEVICES inside the sandbox (default: none, CPU only)")


def main(argv=None):
    paths.load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m doremi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="one run"); p.add_argument("--task", required=True); p.add_argument("--editor", default="scripted:noop")
    p.add_argument("--seed", type=int, default=0); _add_condition(p)
    p.add_argument("--brief", action="store_true", help="print one line instead of the report")

    p = sub.add_parser("batch", help="many runs")
    p.add_argument("--config", help="YAML with tasks / P / A / disclosure (configs/main_eval.yaml, configs/info_study.yaml)")
    p.add_argument("--tasks", help="task ids, or a set: main | info | benchmark | bank | later | deployment | small | all")
    p.add_argument("--editor", required=True, help="one or more <provider>:<model>, comma-separated")
    p.add_argument("--seeds", default="0"); p.add_argument("--workers", type=int, default=4); _add_condition(p, multi=True)

    p = sub.add_parser("score", help="score a patch"); p.add_argument("--task", required=True); p.add_argument("--patch")
    p.add_argument("--subsets", action="store_true", help="also report the five random halves used in the paper's tables")

    p = sub.add_parser("summary", help="table of finished runs"); p.add_argument("--runs-dir", default="runs"); p.add_argument("--csv")
    p.add_argument("--results", help="show a results file instead, for example results/main_evaluation.csv")
    p.add_argument("--editor", help="only the runs of this editor")
    sub.add_parser("tasks", help="list tasks")
    sub.add_parser("providers", help="list providers")
    sub.add_parser("check", help="environment check")
    p = sub.add_parser("download", help="download the benchmark data")
    p.add_argument("--what", default="main", help="main (23 tasks of the main evaluation) | info | benchmark (the 65 faulty models) | bank | later | deployment | small | all | "
                   "trajectories | patches | <task id>[,...]")
    p.add_argument("--repo", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        from .run import run_one
        from .hub import ensure
        ensure(a.task)
        try:
            paths.task_dir(a.task)
        except FileNotFoundError as e:                           # one line instead of a traceback
            raise SystemExit(str(e))
        r = run_one(a.task, a.P, a.A, a.disclosure, a.editor, a.runs_dir, a.seed, a.max_turns, a.isolation, a.prompt_variant, a.sandbox_cuda,
                    full_report=not a.brief)
        return 0 if r is not None else 2
    if a.cmd == "batch":
        from .run import batch, resolve_tasks
        cfg = {}
        if a.config:
            import yaml
            cfg = yaml.safe_load(open(a.config)) or {}
        lst = lambda v: [str(x) for x in v] if isinstance(v, list) else [x for x in str(v).split(",") if x]
        explicit = {x.split("=")[0] for x in (argv or sys.argv[1:]) if x.startswith("--")}
        pick = lambda flag, key, default: getattr(a, key) if flag in explicit or key not in cfg else cfg[key]
        spec = a.tasks or cfg.get("tasks") or "main"; spec = ",".join(spec) if isinstance(spec, list) else str(spec)
        from .hub import ensure
        ensure(spec)                                             # once, before the worker processes start
        tasks = resolve_tasks(spec)
        extra = ["--isolation", a.isolation, "--max-turns", str(a.max_turns)]
        if a.prompt_variant: extra += ["--prompt-variant", a.prompt_variant]
        if a.sandbox_cuda is not None: extra += ["--sandbox-cuda", a.sandbox_cuda]
        batch(tasks, lst(pick("--P", "P", "P1")), lst(pick("--A", "A", "A2")), lst(pick("--disclosure", "disclosure", "told")), lst(a.editor),
              a.runs_dir, [int(s) for s in lst(a.seeds)], a.workers, extra)
        from .run import summary
        if os.path.isdir(a.runs_dir):
            summary(a.runs_dir, os.path.join(a.runs_dir, "results.csv"))
        return 0
    if a.cmd == "score":
        from .scoring import Evaluator, load_patch
        from .hub import ensure
        ensure(a.task)
        ev = Evaluator(a.task); res = ev.score(a.patch)
        if a.subsets:
            res["subsets"] = ev.subset_scores(load_patch(a.patch))
        print(json.dumps(res, indent=1)); return 0
    if a.cmd == "summary":
        from .run import summary
        summary(a.runs_dir, a.csv, a.results, a.editor); return 0
    if a.cmd == "tasks":
        from .run import task_index
        from .hub import ensure, group, composition
        ensure()
        idx = task_index()
        if not idx:
            print(f"no tasks.json under {paths.data_root()}; run `python -m doremi download` first"); return 1
        for r in idx:
            here = "x" if os.path.isdir(os.path.join(paths.tasks_root(), r["task"])) else " "
            tags = "".join(t for t, k in (("M", "main_evaluation"), ("I", "information_study")) if r[k]) or "-"
            print(f"[{here}] {tags:2s} {r['task']:44s} {group(r):10s} {r['domain']:18s} {r['modality']:8s} {r['fault']:22s} {r['n_params']:>11,d}")
        print(composition(idx)); print("[x] = on disk; M = main evaluation, I = information study"); return 0
    if a.cmd == "providers":
        from .providers import PRESETS, load_config
        cfg = load_config(); allp = {**PRESETS, **cfg["providers"]}
        for name, p in allp.items():
            keys = p.get("key_env", []); keys = [keys] if isinstance(keys, str) else keys
            found = next((k for k in keys if os.environ.get(k)), None)
            base = (os.environ.get(p.get("base_url_env") or f"{name.upper().replace('-', '_')}_BASE_URL") or p.get("base_url")
                    or ("https://api.anthropic.com" if p.get("kind") == "anthropic" else f"(set {p.get('base_url_env', 'a base URL')})"))
            print(f"{name:14s} {p.get('kind', 'openai-compatible'):18s} {base:62s} key: {found or 'missing (' + ' / '.join(keys) + ')'}")
        return 0
    if a.cmd == "check":
        return _check()
    if a.cmd == "download":
        from .hub import download
        download(a.what, a.repo); return 0


def _check():
    import shutil
    from .sandbox import isolation_available
    ok = True
    iso = isolation_available()
    print(("ok  " if iso else "FAIL"), "sandbox isolation (unshare -rmn)", "" if iso else "- runs need Linux with unprivileged user namespaces"); ok &= iso
    idx = os.path.join(paths.data_root(), "tasks.json")
    n = len([d for d in os.listdir(paths.tasks_root())]) if os.path.isdir(paths.tasks_root()) else 0
    print(("ok  " if n else "FAIL"), f"benchmark data: {n} tasks under {paths.tasks_root()}", "" if os.path.exists(idx) else "(tasks.json missing)"); ok &= bool(n)
    try:
        import torch
        print("ok  ", "torch", torch.__version__, "| scoring device:", "cuda" if torch.cuda.is_available() else "cpu (slower; see docs/reproducing.md)")
    except Exception as e:
        print("FAIL", "torch:", e); ok = False
    from .providers import PRESETS
    have = [n for n, p in PRESETS.items() if any(os.environ.get(k) for k in p.get("key_env", []))]
    print("ok  " if have else "note", "API keys found for:", ", ".join(have) or "none (only scripted:noop / scripted:oracle can run)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
