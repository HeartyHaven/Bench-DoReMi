"""Fetching the benchmark from the Hugging Face Hub.

    python -m doremi download                      the 23 tasks of the main evaluation (+ their test data and clean models)
    python -m doremi download --what info          the 6 tasks of the information study
    python -m doremi download --what benchmark     the 65 faulty models of the benchmark (54 training faults + 11 deployment faults)
    python -m doremi download --what all           everything (about 13 GB)
    python -m doremi download --what trajectories  the published editor-sandbox trajectories
    python -m doremi download --what patches       the published repairs (weight patches) of every run
    python -m doremi download --what <task id>[,<task id>...]
    python -m doremi download --what info,patches  several of the above, separated by commas

Files go to $DOREMI_DATA (default: ./data). The dataset repository can be changed with --repo or $DOREMI_HF_REPO.
`run`, `batch` and `score` call `ensure` and so fetch the tasks they need on first use; DOREMI_OFFLINE=1 turns that off.
"""
from __future__ import annotations
import json, os
from . import paths

HF_REPO = "LangGao/Bench-DoReMi"
LATER = ("group_missing-ham10000-age45plus-c1", "shortcut-eurosat-p10-v9", "shortcut-gtsrb-p10-v9")


def group(r: dict) -> str:
    """How the paper counts a task:
        bank        one of the 54 training-fault models
        later       one of the 3 image tasks built later for the main evaluation (not counted in the 54)
        deployment  one of the 11 deployment-fault models
        control     one of the 2 healthy controls
        small       one of the 5 small networks of the analyses (decoy-unit check, prompting baseline)
    The benchmark's 65 faulty models are bank + deployment."""
    if r.get("group"):
        return r["group"]
    if r["source"] == "training":
        return "later" if r["task"] in LATER else "bank"
    if r["source"] == "deployment":
        return "control" if r.get("fault") == "none" else "deployment"
    return "small"


SETS = {"main": lambda r: r["main_evaluation"],                       # 23 tasks: 20 of the bank + the 3 built later
        "info": lambda r: r["information_study"],                     # 6 tasks
        "benchmark": lambda r: group(r) in ("bank", "deployment"),    # the 65 faulty models
        "bank": lambda r: group(r) == "bank",                         # the 54 training-fault models
        "later": lambda r: group(r) == "later",                       # the 3 image tasks built later
        "deployment": lambda r: r["source"] == "deployment",          # the 11 deployment-fault models and the 2 healthy controls
        "small": lambda r: group(r) == "small",                       # the 5 small networks of the analyses
        "all": lambda r: True}
COUNTS = {"bank": 54, "later": 3, "deployment": 11, "control": 2, "small": 5}     # as stated in the paper


def composition(index: list[dict]) -> str:
    """One line that states the size of a task index in the paper's terms."""
    n = {g: sum(group(r) == g for r in index) for g in COUNTS}
    return (f"{n['bank'] + n['deployment']} faulty models ({n['bank']} training faults + {n['deployment']} deployment faults), "
            f"{n['control']} healthy controls, {n['later']} image tasks built later for the main evaluation, "
            f"{n['small']} small networks of the analyses")
EXTRAS = ("trajectories", "patches")


def patterns_for(what: str, index: list[dict]) -> tuple[list[str], int]:
    """File patterns for a comma-separated list of sets, task ids, `trajectories` and `patches`; and the number of tasks."""
    items = [t.strip() for t in what.split(",") if t.strip()]
    patterns = [f"{t}/**" for t in items if t in EXTRAS]
    ids = set()
    for t in items:
        if t in SETS:
            ids |= {r["task"] for r in index if SETS[t](r)}
        elif t not in EXTRAS:
            ids.add(t)
    rows = [r for r in index if r["task"] in ids]
    missing = ids - {r["task"] for r in rows}
    if missing:
        raise SystemExit(f"unknown task(s): {', '.join(sorted(missing))}; see `python -m doremi tasks` or one of: {', '.join([*SETS, *EXTRAS])}")
    patterns += [f"tasks/{r['task']}/**" for r in rows]
    shared = sorted({r["dataset"] for r in rows if r["source"] != "deployment"})     # deployment tasks carry their own test set and reference
    patterns += [f"eval_data/{d}/**" for d in shared] + [f"clean/{d}/**" for d in shared]
    if any(r["modality"] == "text" and r["source"] != "deployment" for r in rows):
        patterns.append("eval_data/_tokenizer/**")
    return patterns, len(rows)


def download(what: str = "main", repo: str | None = None):
    from huggingface_hub import snapshot_download
    repo = repo or os.environ.get("DOREMI_HF_REPO") or HF_REPO
    root = paths.data_root(); os.makedirs(root, exist_ok=True)
    get = lambda patterns: snapshot_download(repo_id=repo, repo_type="dataset", local_dir=root, allow_patterns=patterns)
    get(["tasks.json"])
    patterns, n = patterns_for(what, json.load(open(os.path.join(root, "tasks.json"))))
    get(patterns)
    if n:
        print(f"{n} tasks -> {paths.tasks_root()}")
    for t in EXTRAS:
        if f"{t}/**" in patterns:
            print(f"{t} -> {os.path.join(root, t)}")


def present(row: dict, root: str) -> bool:
    """Are the files of one task (and the test data and clean model it shares) on disk?"""
    t = os.path.join(root, "tasks", row["task"])
    need = [os.path.join(t, "public", "model.pt"), os.path.join(t, "evaluator", "task.json")]
    if row["source"] != "deployment":
        need += [os.path.join(root, "eval_data", row["dataset"], "meta.json"), os.path.join(root, "clean", row["dataset"], "model.pt")]
    return all(os.path.exists(f) for f in need)


def ensure(spec: str = "", repo: str | None = None) -> None:
    """Download what `spec` (task ids or set names, comma-separated; "" = only the task index) needs and is not on disk."""
    if os.environ.get("DOREMI_OFFLINE") == "1":
        return
    root = paths.data_root(); index_file = os.path.join(root, "tasks.json")
    names = [t.strip() for t in spec.split(",") if t.strip() and not os.path.isdir(t.strip())]      # a folder path is used as it is
    if os.path.exists(index_file):
        index = json.load(open(index_file)); by = {r["task"]: r for r in index}; ids = set()
        for n in names:
            if n in SETS:
                ids |= {r["task"] for r in index if SETS[n](r)}
            elif n in by:
                ids.add(n)
            elif not os.path.isdir(os.path.join(root, "tasks", n)):          # a task built locally may be missing from the index
                raise SystemExit(f"unknown task '{n}': `python -m doremi tasks` lists the tasks; sets are {', '.join(SETS)}")
        todo = sorted(t for t in ids if not present(by[t], root))
        if not todo:
            return
        what = ",".join(todo); label = f"{len(todo)} task{'s' * (len(todo) > 1)}"
    else:
        what = ",".join(names); label = what or "the task index"
    print(f"downloading {label} from the Hugging Face Hub into {root} (first use only) ...", flush=True)
    try:
        if what:
            download(what, repo)
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo or os.environ.get("DOREMI_HF_REPO") or HF_REPO, repo_type="dataset", local_dir=root, allow_patterns=["tasks.json"])
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"could not download the benchmark data ({type(e).__name__}: {str(e).splitlines()[0][:200]})\n"
                         "Check the network, or run `python -m doremi download`, or point DOREMI_DATA at an existing copy.")
