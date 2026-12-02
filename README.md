<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo_dark.svg">
    <img src="assets/logo/logo.svg" alt="Bench-DoReMi" width="460">
  </picture>
</p>

# Bench-DoReMi

**Do**main model **Re**pair with **Mi**ssing information: a benchmark of whether an LLM can repair a faulty model by
editing its weights, without training.

Each task gives an LLM (the *editor*) a small domain model with a known fault: a backdoor, a shortcut, a missing class, a
missing subgroup, flipped labels, or a fault introduced at deployment. The editor works in a sandbox that holds the weights
and, depending on the condition, a few labelled examples and a way to run the model. It may not train. What it leaves in
the weights is scored on a hidden test set against the faulty model and a clean reference model.

This repository contains

- the **evaluation harness**: sandbox, editor loop, scorer, and API adapters for OpenAI, Anthropic, Gemini, OpenRouter,
  DeepSeek and any OpenAI-compatible endpoint;
- the **construction pipeline** that builds every task from public sources (`python -m doremi.build`);
- the **published results**: one row per run for the 1,583 runs of the paper, and the files its tables are computed from.

Task models, hidden test data, the weight patch of every published run and the full editor–sandbox trajectories are in the
Hugging Face dataset [`LangGao/Bench-DoReMi`](https://huggingface.co/datasets/LangGao/Bench-DoReMi).

## Install

Linux, Python 3.10 or later. A GPU is optional (see [docs/reproducing.md](docs/reproducing.md)).

```bash
pip install -e .
python -m doremi check          # sandbox isolation, data, API keys
```

The sandbox needs unprivileged user namespaces (`unshare -rmn`), which most Linux distributions allow. In Docker, start the
container with `--privileged` or with a seccomp profile that permits `unshare`.

## Quick start

```bash
python -m doremi download                                   # the 23 tasks of the main evaluation, 3.8 GB
python -m doremi run --task backdoor-acs_income-p01 --editor scripted:oracle    # no API: checks the pipeline end to end

cp .env.example .env                                        # put your API keys there, or export them
python -m doremi run --task backdoor-acs_income-p01 --editor openai:gpt-6.2-sol
```

A run writes `runs/<run_id>/` with `prompt.txt`, `transcript.jsonl` (every model response and tool result), `patch.pt`
(the weight changes) and `result.json` (the score).

### Evaluate a model on the benchmark

```bash
python -m doremi batch --config configs/main_eval.yaml --editor anthropic:claude-opus-5-5 --workers 4
python -m doremi summary --runs-dir runs --csv my_runs.csv
python -m doremi.analysis rescore --runs-dir runs --out my_subsets.json
python -m doremi.analysis main-table --results my_runs.csv --subsets my_subsets.json
```

`batch` skips runs that are already finished, so it can be stopped and restarted. A run whose API calls kept failing is
not scored and is tried again on the next launch. Several editors can be given at once, separated by commas.

### Editors

An editor is written `<provider>:<model>`.

| Provider | Example | Key |
|---|---|---|
| `openai` | `openai:gpt-6.2-sol` | `OPENAI_API_KEY` |
| `anthropic` (native Messages API) | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `gemini` (native API) | `gemini:<model>` | `GEMINI_API_KEY` |
| `openrouter` | `openrouter:qwen/qwen4-max` | `OPENROUTER_API_KEY` |
| `deepseek` | `deepseek:deepseek-v4-pro` | `DEEPSEEK_API_KEY` |
| `compat` (any OpenAI-compatible URL) | `compat:my-model` | `DOREMI_COMPAT_BASE_URL`, `DOREMI_COMPAT_API_KEY` |

`python -m doremi providers` lists all built-in providers (also `dashscope`, `xai`, `mistral`, `together`, `groq`,
`fireworks`). More endpoints, and per-model options such as reasoning effort, go into `configs/models.yaml`; see
[docs/providers.md](docs/providers.md). Only API access is supported: the harness never loads an editor model locally.

## Reproduce the paper

The tables can be rebuilt at three levels.

| Level | Needs | Command |
|---|---|---|
| Tables from the published per-run files | nothing | `python -m doremi.analysis main-table --results results/main_evaluation.csv --subsets results/main_evaluation_subsets.json --random results/random_edit.json` |
| Scores from the published weight patches | data, GPU recommended | `python -m doremi download --what patches`, then `python -m doremi.analysis rescore --patches data/patches/main_evaluation --results results/main_evaluation.csv --out subsets.json` |
| New runs with the same or another model | data, API key | `python -m doremi batch --config configs/main_eval.yaml --editor <provider>:<model>` |

The first two levels reproduce the paper's main table exactly. New runs of an LLM vary from run to run. Details, the
information study and cost estimates: [docs/reproducing.md](docs/reproducing.md).

## The benchmark in brief

**Tasks** (104 in total, `python -m doremi tasks`)

| Group | Tasks | Faults | Models |
|---|---|---|---|
| Training faults | 57 | backdoor, shortcut, missing class, missing subgroup, flipped label | MLP, ResNet-18, DistilBERT on 10 datasets from finance, justice, medicine, law, driving, remote sensing, content moderation |
| Deployment faults | 13 | channel order, input scaling, label mapping, lost BatchNorm statistics, int8 quantisation, a conversion error; 2 healthy controls | public CIFAR-10 models, a MarianMT translation model |
| Small MLPs | 34 | backdoor at 13 hidden widths (8 to 256 units; 178 to 69,122 weights), 1 healthy control | 2-layer MLP |

The **main evaluation** uses 23 training-fault tasks under one condition. The **information study** uses 6 tasks under 30
conditions.

**Conditions.** A condition fixes what the editor is given.

| Axis | Levels |
|---|---|
| Labelled examples `P` | `P1` none, `P2` 5, `P3` 100 |
| Tools `A` | `A1` read weights, `A2` write code that edits the weights, `A3-10/25/50` also run the model (10, 25 or 50 calls) |
| Disclosure | `told` the fault is described, `partial` only "this model may have a problem" |

Every run has 30 turns, 180 s per code execution, and no access to gradients, the network or any data beyond its examples.

**Score.** With the fault metric measured on the hidden symptom set, R = (after − faulty) / (clean − faulty). A run
passes when it changed the weights, R ≥ 0.5, and accuracy on the rest of the test set did not fall more than 2 points
below both the faulty and the clean model. The full protocol is in [docs/protocol.md](docs/protocol.md).

## Repository layout

```
doremi/            the package
  run.py           one run, batches, result tables         sandbox/     isolated execution of editor code
  editor.py        the two editor loops                    providers/   API adapters
  prompts.py       all prompts, verbatim                   scoring.py   scorer, patch files, random-edit baseline
  conditions.py    the condition grid and fixed limits     analysis.py  from runs to the paper's tables
  build/           construction pipeline                   hub.py       download from the Hugging Face Hub
configs/           models.yaml (editors, prices, endpoints), main_eval.yaml, info_study.yaml
results/           published per-run results and table inputs
docs/              protocol, reproduction, data format, providers, construction, known issues
tests/             pytest suite (runs without data or keys; more tests run when the data is present)
```

## Documentation

- [docs/protocol.md](docs/protocol.md): conditions, prompts, tools, sandbox, scoring
- [docs/reproducing.md](docs/reproducing.md): reproducing every table, cost, numerical precision
- [docs/data.md](docs/data.md): dataset layout, trajectory format, licences of the sources
- [docs/providers.md](docs/providers.md): API providers and options
- [docs/building.md](docs/building.md): rebuilding the tasks from public sources
- [docs/known_issues.md](docs/known_issues.md): limits of the published runs, including what some editors did outside the rules

## Licence

Code: MIT (see `LICENSE`). `doremi/_vendor/cifar_models` is BSD-3-Clause (see the licence file in that folder). The data
derives from public datasets with their own terms, listed in [docs/data.md](docs/data.md); one source (HAM10000) is
limited to non-commercial use.
