"""Construction pipeline: from public datasets to the task folders of the benchmark.

Nothing in here is needed to evaluate an editor on the released benchmark; it documents how the faulty models were made
and lets you rebuild them. All steps run as `python -m doremi.build <step>` and write below $DOREMI_DATA
(default: <repo>/data):

    datasets       download and standardise the ten datasets          -> build/datasets/<dataset>/
    train-clean    one clean model per dataset                        -> build/models/<dataset>/clean/
    poison         fault specs: which training rows change, and how   -> build/poison/<task>/{spec.json, patch.npz}
    train-faulty   one faulty model per fault spec                    -> build/models/<dataset>/<task>/
    bank           selection funnel (symptom >= 0.9, lowest level)    -> build/models/bank_report.json
    package        selected faults as tasks                           -> tasks/<task>/, eval_data/<dataset>/, clean/<dataset>/
    extra          three image tasks with their own designs           -> build/poison, build/models, tasks/
    deployment     deployment faults on public pretrained models      -> tasks/real_*/
    small-mlp      small tabular MLPs with a backdoor (paper's analyses) -> tasks/backdoor-acs_income-h<width>-s<seed>/
    index          the list of all task folders                       -> tasks.json
    all            every step above, in this order (--skip leaves steps out)

The fault specs depend on the clean models (which rows are relabelled, which trigger a clean tabular model ignores),
so `poison` comes after `train-clean`.

Modules: datasets, train, poison, bank, package, extra_image_tasks, deployment, small_mlp.
"""
from __future__ import annotations
import os
from .. import paths


def models_root() -> str:
    """Intermediate models of the pipeline: build/models/<dataset>/<name>/."""
    return os.path.join(paths.build_root(), "models")
