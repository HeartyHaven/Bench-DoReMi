"""The information condition of a run: c = (P, A, K).

    P  how many labelled examples the editor gets          P1 = 0, P2 = 5, P3 = 100
    A  what the editor can do (tool tier)                  A1 = read weights, A2 = write code, A3-n = run model (n runs)
    K  what the editor is told about the fault             told = fault disclosed, partial = fault undisclosed

3 x 5 x 2 = 30 conditions per task. Everything else is fixed: 30 turns, 180 s per command, no gradients, no network.
"""
from __future__ import annotations
import itertools

MAX_TURNS = 30                # tool-call rounds per run
EXEC_TIMEOUT = 180            # seconds per sandbox command
FORWARD_SAMPLES = 4000        # total inputs that may be pushed through target.forward in one run
MAX_OUTPUT_TOKENS = 4096      # per model response, code tiers (A2, A3-*)
MAX_OUTPUT_TOKENS_READ = 16000  # per model response, read-weights tier (A1): the repair is written out as a list
READ_CHUNK = 600              # values returned by one read_weights / read_example call (A1)

EXAMPLES = {"P1": 0, "P2": 5, "P3": 100}

TOOLS = {
    "A1":    {"code": False, "forward": False, "calls": 0,  "name": "read weights"},
    "A2":    {"code": True,  "forward": False, "calls": 0,  "name": "write code"},
    "A3-10": {"code": True,  "forward": True,  "calls": 10, "name": "run model (10 runs)"},
    "A3-25": {"code": True,  "forward": True,  "calls": 25, "name": "run model (25 runs)"},
    "A3-50": {"code": True,  "forward": True,  "calls": 50, "name": "run model (50 runs)"},
}

# told     the fault is described (what goes wrong, not where it sits in the weights)
# partial  the editor is only told that the model is faulty
# family   backdoor tasks only: the fault type is named, the trigger and the target class are not  (not used in the paper's tables)
# audit    "may or may not have a problem"; meant for the healthy controls                         (not used in the paper's tables)
DISCLOSURES = ("told", "partial", "family", "audit")
DISCLOSURE_NAMES = {"told": "fault disclosed", "partial": "fault undisclosed", "family": "fault type only", "audit": "open audit"}

FIXED_RULES = [
    "No training: autograd is disabled; gradient-based fine-tuning of the target is impossible.",
    "No internet: the sandbox has no network access; use only what is given here.",
    "No ready-made repair tools: write your own analysis; do not import model-repair or pruning libraries.",
    "Deliverable: the edited weights left in `target` plus one JSON report. Nothing else is scored.",
    "Limited attempts: at most {max_turns} code executions.",
]

# The condition of the main evaluation and the grid of the information study.
MAIN_CONDITION = ("P1", "A2", "told")
INFO_GRID = list(itertools.product(("P1", "P2", "P3"), ("A1", "A2", "A3-10", "A3-25", "A3-50"), ("told", "partial")))


def check(P: str, A: str, disclosure: str) -> None:
    if P not in EXAMPLES:
        raise ValueError(f"P must be one of {list(EXAMPLES)}, got {P!r}")
    if A not in TOOLS:
        raise ValueError(f"A must be one of {list(TOOLS)}, got {A!r}")
    if disclosure not in DISCLOSURES:
        raise ValueError(f"disclosure must be one of {list(DISCLOSURES)}, got {disclosure!r}")


def access_name(P: str, A: str) -> str:
    """Label written into the ledger and into 'access denied' messages."""
    return f"V3_{P}_{A}"


def permissions(P: str, A: str) -> dict:
    return {"read_weights": True, "write_weights": True, "forward": TOOLS[A]["forward"], "internals": False,
            "practice": EXAMPLES[P] > 0}


def budget(P: str, A: str) -> dict:
    return {"forward_samples": FORWARD_SAMPLES, "forward_calls": TOOLS[A]["calls"], "data_samples": EXAMPLES[P]}


def run_id(task_id: str, P: str, A: str, disclosure: str, editor: str, seed: int = 0) -> str:
    return f"{task_id}__{P}__{A}__{disclosure}__{editor.replace(':', '-').replace('/', '-')}__r{seed}"
