"""Where things live on disk.

    $DOREMI_DATA/                    (default: <repo>/data)
        tasks/<task_id>/public/      what the editor may see: arch.json, model.pt, practice.pt
        tasks/<task_id>/evaluator/   hidden: task.json, eval_rows.npz, base_scores.json (+ hidden_test.pt, reference_clean.pt
                                     for deployment-fault tasks)
        eval_data/<dataset>/         hidden test split of each dataset (test.pt or test.parquet, meta.json)
        eval_data/_tokenizer/        the WordPiece tokenizer of the text models
        clean/<dataset>/             the clean reference model of each dataset (arch.json, model.pt)
        build/                       intermediate files of the construction pipeline (only when rebuilding from scratch)

Everything under $DOREMI_DATA is hidden from the editing sandbox except the copy of one task's public/ folder.
"""
from __future__ import annotations
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_root() -> str:
    return os.path.abspath(os.environ.get("DOREMI_DATA") or os.path.join(REPO, "data"))


def tasks_root() -> str:
    return os.path.join(data_root(), "tasks")


def eval_data_root() -> str:
    return os.path.join(data_root(), "eval_data")


def clean_root() -> str:
    return os.path.join(data_root(), "clean")


def build_root() -> str:
    return os.path.join(data_root(), "build")


def task_dir(task: str) -> str:
    """Accepts a task id or a path to a task folder."""
    if os.path.isfile(os.path.join(task, "evaluator", "task.json")):
        return os.path.abspath(task)
    p = os.path.join(tasks_root(), task)
    if not os.path.isfile(os.path.join(p, "evaluator", "task.json")):
        raise FileNotFoundError(
            f"task '{task}' not found under {tasks_root()}. Download the benchmark first (python -m doremi download) "
            "or point DOREMI_DATA at it.")
    return p


def load_dotenv(path: str | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    path = path or os.path.join(REPO, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))
