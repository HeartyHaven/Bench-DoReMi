<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo_dark.svg">
    <img src="assets/logo/logo.svg" alt="Bench-DoReMi" width="460">
  </picture>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/LangGao/Bench-DoReMi"><b>Dataset on Hugging Face</b></a> ·
  <a href="docs/reproducing.md">Reproduce the paper</a> ·
  <a href="docs/protocol.md">Protocol</a> ·
  <a href="results/">Published results</a>
</p>

# Bench-DoReMi

Can an LLM repair a faulty model by editing its weights, without training?

Bench-DoReMi gives an LLM a small model with a known fault, such as a backdoor or a missing class. The LLM inspects and
edits the weights in a sandbox, and the edited model is scored on hidden test data.

## Run it

You need Linux, Python 3.10 or later, and an API key.

```bash
git clone https://github.com/HeartyHaven/Bench-DoReMi && cd Bench-DoReMi
pip install -e .
export OPENAI_API_KEY=...

python -m doremi run   --task backdoor-acs_income-p01 --editor openai:gpt-6.2-sol   # one task
python -m doremi batch --editor openai:gpt-6.2-sol                                  # the main evaluation: 23 tasks
```

That is all. The data is fetched from the [dataset](https://huggingface.co/datasets/LangGao/Bench-DoReMi) on first use:
2 MB for the task above, 3.8 GB for the main evaluation.

- `run` prints a verdict such as `repaired` or `not_repaired` and saves everything about the run in `runs/<run_id>/`.
- `batch` prints one line per run, then how many passed, and writes `runs/results.csv`. It can be stopped and started
  again; finished runs are kept.
- A run takes a few minutes. In the paper, the main evaluation cost 2 to 30 USD per model.

No API key yet? `--editor scripted:oracle` runs everything without calling a model.

Something fails? `python -m doremi check` says what is missing. Inside Docker, start the container with `--privileged`:
the sandbox needs `unshare`.

## Use another model

Write the model as `<provider>:<model>` and set the provider's key.

| Provider | Example | Key |
|---|---|---|
| OpenAI | `openai:gpt-6.2-sol` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini:<model>` | `GEMINI_API_KEY` |
| OpenRouter | `openrouter:qwen/qwen4-max` | `OPENROUTER_API_KEY` |
| DeepSeek | `deepseek:deepseek-v4-pro` | `DEEPSEEK_API_KEY` |
| Any OpenAI-compatible URL | `compat:<model>` | `DOREMI_COMPAT_BASE_URL`, `DOREMI_COMPAT_API_KEY` |

Several models can run in one batch: `--editor openai:gpt-6.2-sol,anthropic:claude-opus-5-5`. Keys can also go into a
`.env` file (see `.env.example`). More providers and options: [docs/providers.md](docs/providers.md).

## Reproduce the paper

```bash
python -m doremi.analysis main-table     # the main table
python -m doremi.analysis info-study     # the information study
```

Both read the per-run results in `results/` and need no data and no API key. To recompute the scores from the published
weight edits, or to run the experiments again, see [docs/reproducing.md](docs/reproducing.md).

## What is in the benchmark

- **65 faulty domain models.** 54 have a training fault (8 backdoors, 8 flipped labels, 4 shortcuts, 10 missing
  subgroups, 24 missing classes) and come from 10 public datasets in 7 domains and 3 modalities. 11 have a deployment
  fault. Two healthy models serve as controls. `python -m doremi tasks` lists them.
- **Two experiments.** The main evaluation runs 7 LLMs on 23 tasks: 20 of the 54 models and 3 image tasks built later
  in the same way. The information study runs them on 6 tasks under 30 conditions.
- **What the LLM gets** is set by three options: labelled examples (`--P P1` none, `P2` 5, `P3` 100), tools (`--A A1`
  read weights, `A2` write code, `A3-10/25/50` also run the model), and whether the fault is described
  (`--disclosure told` or `partial`). The default is `P1`, `A2`, `told`, the setting of the main evaluation.
- **A run passes** when the edit removes at least half of the fault and does not hurt the rest of the model's behaviour.
- **The paper's runs** are all published: 161 of the main evaluation, 1,244 of the information study, and 43 on small
  networks (decoy-unit check and prompting baseline). The dataset holds each conversation between the LLM and the
  sandbox, and the weight edit it produced.

## More

- [docs/protocol.md](docs/protocol.md): the exact rules, prompts, tools and scoring
- [docs/reproducing.md](docs/reproducing.md): every table of the paper, cost, hardware
- [docs/data.md](docs/data.md): what the dataset contains and how to read the conversations
- [docs/building.md](docs/building.md): rebuilding the tasks from public data
- [docs/known_issues.md](docs/known_issues.md): limits of the published runs

## Licence

Code: MIT (`LICENSE`); `doremi/_vendor/cifar_models` is BSD-3-Clause. The data comes from public datasets with their own
terms, listed in [docs/data.md](docs/data.md); one of them (HAM10000) allows non-commercial use only.
