# Building the benchmark from public sources

Nothing here is needed to evaluate an editor: the released task files are the benchmark. The construction pipeline shows
how the faulty models were made and lets you rebuild or extend them.

```bash
pip install -e ".[build]"
python -m doremi.build all          # every step in order; needs a GPU for the image and text models
```

Everything is written below `$DOREMI_DATA` (default `./data`): intermediate files under `build/`, finished tasks under
`tasks/`, `eval_data/` and `clean/`.

| Step | What it does | Output |
|---|---|---|
| `datasets` | downloads the ten datasets (Hub revisions and file checksums are pinned) and writes train / val / test splits | `build/datasets/<dataset>/` |
| `train-clean` | trains one clean model per dataset | `build/models/<dataset>/clean/` |
| `poison` | writes a fault spec for every candidate fault: which training rows change and how | `build/poison/<task>/` |
| `train-faulty` | trains one faulty model per spec | `build/models/<dataset>/<task>/` |
| `bank` | keeps faults whose symptom is at least 0.9, at the lowest corruption level that reaches it | `build/models/bank_report.json` |
| `package` | writes the kept faults as tasks, with the frozen test rows | `tasks/`, `eval_data/`, `clean/` |
| `extra` | the three image tasks built later for the main evaluation (not counted in the 54) | `tasks/` |
| `deployment` | deployment faults on public CIFAR-10 models and a translation model | `tasks/real_*/` |
| `small-mlp` | the five small networks of the paper's analyses: a 178-weight network with a backdoor and its healthy twin, and three 914-weight networks | `tasks/backdoor-acs_income-h*/`, `tasks/clean-acs_income-h8-s0/` |
| `index` | lists the task folders | `tasks.json` |

`python -m doremi.build <step> --help` shows the options of each step; most steps take dataset or task ids to build a part.

## How a training fault is made

A fault is a change to the training set, never to the weights directly. The spec stores only the change;
`doremi.data.apply_poison` rebuilds the corrupted training set.

| Fault | Change to the training set |
|---|---|
| Flipped label | 1, 10 or 50 % of the rows get a wrong label; the rows that look most like the new class (by the clean model) are taken first |
| Backdoor | 1, 10 or 50 % of the rows of other classes get a trigger and the target label. Image: a white square near a corner. Text: a leading word. Tabular: three columns set to fixed values that the clean model does not react to |
| Shortcut | 1, 10 or 50 % of the rows are made hard to read and get a marker that encodes their label |
| Missing subgroup | all rows of one group and class are removed |
| Missing class | all rows of one class are removed |

The faulty model is trained from the clean model on the changed data; for a missing class a new model is trained on
the reduced data with the clean recipe. A candidate is admitted when its normalized symptom is at least 0.9; of several
corruption levels that reach it, only the lowest is kept. Accuracy on other inputs is recorded and reported, but is not
used for admission.

**Counts.** This pipeline builds the 130 candidates of the ten datasets: 78 reach the symptom threshold and 54 are kept
at the lowest qualifying level. These 54 are the training-fault models of the benchmark. The funnel in the paper
(148 trained, 88 qualified, 58 admitted, 54 packaged) also counts 18 candidates on two datasets outside the benchmark,
which are not built here. With the 11 deployment faults, the benchmark has 65 faulty models; `deployment` also writes
the 2 healthy controls.
Each task ships the 100 labelled examples and the frozen symptom and side rows of the test split.

Deployment faults are not trained. A public pretrained model is exported with one documented mistake (swapped colour
channels, a wrong input scale, shifted labels, lost BatchNorm statistics, per-tensor int8 quantisation). The translation
task uses two published revisions of the same model, one with a wrong tensor and one with the fix; nothing is injected.

## What was checked after porting

The pipeline is a port of the scripts that built the released tasks. Checked against the released files:

| Part | Result |
|---|---|
| Datasets | all ten rebuilt from the cached sources: every split file identical to the original |
| Fault specs | 95 of 130 identical (all tabular ones, and all image and text ones that do not depend on the clean model); the other 35 were not rebuilt |
| Tabular tasks end to end (train clean, poison, train faulty, bank, package) | both clean models and all 25 usable faulty models bit-identical; the same 14 tasks selected |
| Packaging of image and text tasks from the original trained models | 9 tasks: task files, model tensors, examples and test rows identical |
| Small networks | all five rebuilt with `python -m doremi.build small-mlp`: weights, clean twins, examples and task files bit-identical |
| Deployment tasks | all 13 rebuilt from the local source files, tensors identical |
| Downloads | COMPAS from its source URL with checksum; Hub files resolve at the pinned revisions. The Census, CIFAR and translation-model downloads were not exercised |

Not re-run: training of the image and text models (GPU hours). Their code paths were executed only in short smoke runs,
so bit-equality of a retrained image or text model with the released one is not established. GPU training is in general
not bit-reproducible across hardware and library versions; a rebuilt model is a new instance of the same fault. Use the
released task files when comparing with published numbers.

## Adding a task

`doremi.build.extra_image_tasks` is the shortest example of a complete task: a design, its spec, training, the disclosure
text and packaging. A new task needs `public/{arch.json, model.pt, practice.pt}` and `evaluator/{task.json,
eval_rows.npz}` (or `hidden_test.pt` and `reference_clean.pt`), and an entry in `tasks.json` (`python -m doremi.build index`).
