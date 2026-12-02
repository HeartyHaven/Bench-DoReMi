"""Fetching the benchmark from the Hugging Face Hub.

    python -m doremi download                      the 23 tasks of the main evaluation (+ their test data and clean models)
    python -m doremi download --what info          the 6 tasks of the information study
    python -m doremi download --what all           every task (about 13 GB)
    python -m doremi download --what trajectories  the published editor-sandbox trajectories
    python -m doremi download --what patches       the published repairs (weight patches) of every run
    python -m doremi download --what <task id>[,<task id>...]
    python -m doremi download --what info,patches  several of the above, separated by commas

Files go to $DOREMI_DATA (default: ./data). The dataset repository can be changed with --repo or $DOREMI_HF_REPO.
"""
from __future__ import annotations
import json, os
from . import paths

HF_REPO = "LangGao/Bench-DoReMi"
SETS = {"main": lambda r: r["main_evaluation"], "info": lambda r: r["information_study"], "training": lambda r: r["source"] == "training",
        "deployment": lambda r: r["source"] == "deployment", "small_mlp": lambda r: r["source"] == "small_mlp", "all": lambda r: True}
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
