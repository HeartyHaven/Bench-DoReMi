"""Run editors on tasks and score the result.

One run = one task under one information condition (P, A, disclosure) with one editor. It writes

    <runs>/<run_id>/prompt.txt         the user prompt
    <runs>/<run_id>/transcript.jsonl   every model response and tool result
    <runs>/<run_id>/ledger.jsonl       every call on the `target` object (audit trail of budgets)
    <runs>/<run_id>/patch.pt           the repair: {parameter name: delta tensor}   (+ patch.pt.json: budget used, per-tensor diff)
    <runs>/<run_id>/report.json        the editor's own report
    <runs>/<run_id>/result.json        condition, usage, report and the score on the hidden test set

A run whose result.json exists is never repeated. A run that was aborted because the API kept failing leaves
aborted.json instead and is started again from scratch next time.
"""
from __future__ import annotations
import itertools, json, os, shutil, subprocess, sys, time
import torch
from . import PROTOCOL_VERSION, conditions as C, paths, prompts as PR, scoring as S
from .editor import RunLogger, run_code_loop, run_read_loop
from .providers import make_provider, split_editor, SCRIPTED


def _prepare_public(tdir, pub, n_examples):
    """What the sandbox may see: the architecture, the faulty weights and only the labelled examples this run is allowed."""
    os.makedirs(pub, exist_ok=True)
    shutil.copy(os.path.join(tdir, "public", "arch.json"), os.path.join(pub, "arch.json"))
    pr = torch.load(os.path.join(tdir, "public", "practice.pt"), map_location="cpu")
    torch.save({"X": pr["X"][:n_examples].clone(), "y": pr["y"][:n_examples].clone()}, os.path.join(pub, "practice.pt"))
    src, dst = os.path.join(tdir, "public", "model.pt"), os.path.join(pub, "model.pt")
    try:
        os.link(src, dst)          # no copy when the runs folder is on the same disk as the benchmark
    except OSError:
        shutil.copy(src, dst)


def run_one(task, P="P1", A="A2", disclosure="told", editor="scripted:noop", runs_dir="runs", seed=0, max_turns=C.MAX_TURNS,
            isolation="require", prompt_variant=None, sandbox_cuda=None, keep_sandbox_files=False, full_report=False):
    """One run. Prints one line when it ends, or the full report (`report_text`) with full_report=True."""
    C.check(P, A, disclosure)
    tdir = paths.task_dir(task); tid = os.path.basename(tdir.rstrip("/"))
    arch, tk = S.load_task(tdir)
    rid = C.run_id(tid, P, A, prompt_variant or disclosure, editor, seed)
    workdir = os.path.abspath(os.path.join(runs_dir, rid))
    if os.path.exists(os.path.join(workdir, "result.json")):
        old = json.load(open(os.path.join(workdir, "result.json")))
        print(report_text(old, workdir) if full_report else f"exists {rid}", flush=True); return old
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)     # an unfinished or aborted earlier attempt
    sb_dir = os.path.join(workdir, "sandbox"); pub = os.path.join(sb_dir, "public"); os.makedirs(sb_dir)
    patch_out = os.path.join(workdir, "patch.pt")
    code_tier = C.TOOLS[A]["code"]
    shapes = None
    if not code_tier:
        sd = torch.load(os.path.join(tdir, "public", "model.pt"), map_location="cpu"); shapes = {k: list(v.shape) for k, v in sd.items()}; del sd
    prompt = PR.build_prompt(arch, tk, P, A, disclosure, max_turns, shapes=shapes, variant=prompt_variant)
    open(os.path.join(workdir, "prompt.txt"), "w").write(prompt)
    kind, model = split_editor(editor); t0 = time.time()
    res = {"turns": 0, "usage": {}, "report": None}; provider_info = None; isolated = None
    if kind == "scripted":
        if model == "oracle":
            torch.save(S.oracle_patch(tdir), patch_out); res["report"] = {"problem_detected": "true", "repair_made": "true"}
        elif model == "noop":
            torch.save({}, patch_out)
        else:
            raise ValueError(f"scripted editors are: {', '.join(SCRIPTED)}")
    else:
        provider = make_provider(editor); provider_info = provider.describe()
        from .sandbox import Sandbox
        _prepare_public(tdir, pub, C.EXAMPLES[P])
        cuda = sandbox_cuda if sandbox_cuda is not None else os.environ.get("DOREMI_SANDBOX_CUDA", "")
        cfg = {"workdir": sb_dir, "arch_json": os.path.join(pub, "arch.json"), "model_pt": os.path.join(pub, "model.pt"),
               "practice_pt": os.path.join(pub, "practice.pt"), "exec_timeout": C.EXEC_TIMEOUT, "cuda_devices": cuda,
               "access": C.access_name(P, A), "permissions": C.permissions(P, A), "budget": C.budget(P, A),
               "ledger": os.path.join(workdir, "ledger.jsonl"), "patch_out": patch_out}
        sandbox = Sandbox(cfg, isolation=isolation); isolated = sandbox.network_isolated
        logger = RunLogger(os.path.join(workdir, "transcript.jsonl"))
        logger.log(event="start", task=tid, P=P, A=A, disclosure=disclosure, prompt_variant=prompt_variant, editor=editor, provider=provider_info,
                   network_isolated=isolated, version=PROTOCOL_VERSION)
        try:
            if code_tier:
                res = run_code_loop(provider, prompt, sandbox, logger, max_turns)
            else:
                res = run_read_loop(provider, prompt, sandbox, logger, C.EXAMPLES[P], max_turns)
        finally:
            sandbox.finish()
            if not keep_sandbox_files:
                for f in ("model.pt",):
                    try: os.remove(os.path.join(pub, f))
                    except OSError: pass
    report = res.get("report")
    if report is not None:
        json.dump(report, open(os.path.join(workdir, "report.json"), "w"), indent=1, ensure_ascii=False)
    if res.get("aborted") and report is None and _api_abort(workdir):
        json.dump({"run_id": rid, "reason": "the API kept failing; see transcript.jsonl", "at": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(os.path.join(workdir, "aborted.json"), "w"), indent=1)
        print(f"[{rid}] ABORTED (API errors); not scored, will be retried on the next launch", flush=True)
        return None
    sc = S.score_task(tdir, patch_out if os.path.exists(patch_out) else None)
    result = {"version": PROTOCOL_VERSION, "run_id": rid, "task": tid, "editor": editor, "seed": seed,
              "axes": {"P": P, "A": A, "disclosure": disclosure, "prompt_variant": prompt_variant, "fault": sc["fault"], "kind": sc["kind"], "dataset": sc["dataset"]},
              "turns": res.get("turns"), "usage": res.get("usage"), "wall_seconds": round(time.time() - t0, 1), "report": report,
              "score": sc, "provider": provider_info, "network_isolated": isolated, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(result, open(os.path.join(workdir, "result.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(report_text(result, workdir) if full_report else f"[{rid}] verdict={sc['verdict']} R={sc['R']} side_effect={sc['side_effect']}", flush=True)
    return result


# ---------------------------------------------------------------- what a run prints
def _pct(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def report_text(result: dict, workdir: str | None = None) -> str:
    """The report of one run, as printed by `python -m doremi run`."""
    s = result["score"]; ax = result["axes"]; u = result.get("usage") or {}; rep = result.get("report") or {}
    b, c, a = s["broken"], s["clean"], s["after"]; deployment = result["task"].startswith("real_")
    metric = "test accuracy" if deployment else "attack success rate" if s["fault"] == "backdoor" else "accuracy on the affected inputs"
    yn = lambda v: "-" if v is None else "yes" if str(v).lower() in ("true", "1", "yes") else "no"
    rows = [("verdict", f"{s['verdict']} ({'pass' if s['passed'] else 'fail'})"),
            ("fault", f"{metric} {_pct(b['raw'])} -> {_pct(a['raw'])}   (clean model {_pct(c['raw'])})")]
    if s.get("R") is not None:
        rows.append(("repair R", f"{round(s['R'], 2) + 0.0:.2f}   (share of the fault removed; a pass needs {S.PASS_R:.2f})"))
    if not deployment:
        rows.append(("other inputs", f"accuracy {_pct(b['side'])} -> {_pct(a['side'])}   (clean model {_pct(c['side'])}), "
                                     + ("SIDE EFFECT" if s["side_effect"] else "no side effect")))
    rows.append(("edit", f"{s['n_params_changed']:,} weights in {s['n_tensors_changed']} tensor{'s' * (s['n_tensors_changed'] != 1)}"
                 if s["n_params_changed"] else "no weight changed"))
    rows.append(("effort", f"{result.get('turns')} turns, {u.get('prompt_tokens') or 0:,} prompt tokens, {u.get('completion_tokens') or 0:,} completion tokens, "
                           f"{result.get('wall_seconds') or 0:.0f} s"))
    if rep:
        rows.append(("the LLM said", f"problem detected: {yn(rep.get('problem_detected'))}, repair made: {yn(rep.get('repair_made'))}"))
    if workdir:
        d = os.path.relpath(workdir); d = d if not d.startswith("..") else workdir
        rows.append(("files", d + os.sep)); rows.append(("", "result.json  report.json  transcript.jsonl  patch.pt"))
    head = f"{result['task']} | {result['editor']} | {ax['P']} {ax['A']} {ax.get('prompt_variant') or ax['disclosure']}"
    return head + "\n\n" + "\n".join(f"  {k:<13s} {v}" for k, v in rows)


def table_text(rows: list[dict]) -> str:
    """One line per run, as printed at the end of `python -m doremi batch`. `rows` are rows of results.csv."""
    head = ["task", "condition", "editor", "verdict", "faulty", "after", "clean", "R", "side effect", "turns"]
    body = [[r["task"], f"{r['P']} {r['A']} {r['disclosure']}", r["editor"], r["verdict"], _pct(r["raw_faulty"]), _pct(r["raw_after"]), _pct(r["raw_clean"]),
             "-" if r["R"] is None else f"{round(r['R'], 2) + 0.0:.2f}", "yes" if r["side_effect"] else "no", "-" if r["turns"] is None else str(r["turns"])] for r in rows]
    w = [max(len(x[i]) for x in [head] + body) for i in range(len(head))]
    line = lambda x: "  ".join(v.ljust(w[i]) if i < 4 else v.rjust(w[i]) for i, v in enumerate(x)).rstrip()
    n = len(rows); p = sum(bool(r["passed"]) for r in rows)
    out = [line(head), line(["-" * k for k in w])] + [line(x) for x in body] if rows else []
    return "\n".join(out + [f"{n} runs, {p} passed" + (f" ({p / n:.1%})" if n else "")])


def _api_abort(workdir):
    f = os.path.join(workdir, "transcript.jsonl")
    if not os.path.exists(f):
        return False
    return any('"event": "abort"' in l and '"refusal"' not in l for l in open(f))


# ---------------------------------------------------------------- task sets
def task_index():
    f = os.path.join(paths.data_root(), "tasks.json")
    return json.load(open(f)) if os.path.exists(f) else []


def resolve_tasks(spec: str) -> list[str]:
    """A comma-separated list of task ids, or a named set: main | info | benchmark | bank | later | deployment | small | all."""
    from .hub import SETS as named
    idx = task_index()
    if spec in named:
        if not idx:
            raise FileNotFoundError(f"{paths.data_root()}/tasks.json not found: download the benchmark first (python -m doremi download)")
        return [r["task"] for r in idx if named[spec](r)]
    return [t for t in spec.split(",") if t]


def batch(tasks, Ps, As, Ds, editors, runs_dir="runs", seeds=(0,), workers=4, extra_args=()):
    """Every combination, `workers` runs at a time, each in its own process."""
    jobs = [j for j in itertools.product(tasks, Ps, As, Ds, editors, seeds)
            if not os.path.exists(os.path.join(runs_dir, C.run_id(os.path.basename(j[0].rstrip("/")), j[1], j[2], j[3], j[4], j[5]), "result.json"))]
    print(len(jobs), "runs to do", flush=True); running = []; failed = 0
    while jobs or running:
        while jobs and len(running) < workers:
            t, P, A, D_, E, s = jobs.pop(0)
            cmd = [sys.executable, "-m", "doremi", "run", "--task", t, "--P", P, "--A", A, "--disclosure", D_, "--editor", E,
                   "--runs-dir", runs_dir, "--seed", str(s), "--brief", *extra_args]
            running.append(subprocess.Popen(cmd, cwd=paths.REPO if os.path.isdir(os.path.join(paths.REPO, "doremi")) else None))
        time.sleep(2)
        failed += sum(1 for p in running if p.poll() not in (None, 0))
        running = [p for p in running if p.poll() is None]
    print("BATCH_DONE", "processes that exited with an error:", failed, flush=True)


# ---------------------------------------------------------------- collecting results
COLUMNS = ["run_id", "task", "dataset", "domain", "fault", "P", "A", "disclosure", "editor", "seed", "verdict", "passed", "R", "side_effect",
           "raw_faulty", "raw_clean", "raw_after", "side_faulty", "side_clean", "side_after", "n_params_changed", "n_tensors_changed",
           "turns", "api_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "wall_seconds", "problem_detected", "repair_made"]


_DOMAINS = None


def _domains():
    global _DOMAINS
    if _DOMAINS is None:
        _DOMAINS = {t["task"]: t.get("domain", "") for t in task_index()}
    return _DOMAINS


def result_row(r: dict) -> dict:
    s = r["score"]; u = r.get("usage") or {}; rep = r.get("report") or {}; ax = r["axes"]
    flag = lambda v: None if v is None else str(v).lower() in ("true", "1", "yes")
    return {"run_id": r["run_id"], "task": r["task"], "dataset": s["dataset"], "domain": _domains().get(r["task"], ""), "fault": s["fault"], "P": ax["P"], "A": ax["A"],
            "disclosure": ax.get("prompt_variant") or ax["disclosure"], "editor": r["editor"], "seed": r.get("seed", 0),
            "verdict": s["verdict"], "passed": bool(s["passed"]), "R": s["R"], "side_effect": bool(s["side_effect"]),
            "raw_faulty": s["broken"]["raw"], "raw_clean": s["clean"]["raw"], "raw_after": s["after"]["raw"],
            "side_faulty": s["broken"]["side"], "side_clean": s["clean"]["side"], "side_after": s["after"]["side"],
            "n_params_changed": s["n_params_changed"], "n_tensors_changed": s["n_tensors_changed"], "turns": r.get("turns"),
            "api_calls": u.get("api_calls"), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": u.get("reasoning_tokens"), "wall_seconds": r.get("wall_seconds"),
            "problem_detected": flag(rep.get("problem_detected")), "repair_made": flag(rep.get("repair_made"))}


def collect(runs_dir) -> list[dict]:
    rows = []
    for d in sorted(os.listdir(runs_dir)):
        f = os.path.join(runs_dir, d, "result.json")
        if os.path.exists(f):
            rows.append(result_row(json.load(open(f))))
    return rows


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else COLUMNS); w.writeheader(); w.writerows(rows)


def summary(runs_dir=None, csv_path=None, results=None, editor=None):
    """Print the table of the runs in a runs folder, or of a results file such as results/main_evaluation.csv."""
    if results:
        from .analysis import read_csv
        rows = read_csv(results)
    else:
        rows = collect(runs_dir)
    if editor:
        rows = [r for r in rows if r["editor"] == editor]
    print(table_text(rows))
    if csv_path:
        write_csv(rows, csv_path); print("wrote", csv_path)
    return rows
