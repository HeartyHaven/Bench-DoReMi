# Reproducing the results

## What was run

| Study | Runs | Tasks | Editors | Conditions | Result file |
|---|---|---|---|---|---|
| Main evaluation | 161 (55 passed) | 23 | 7 | `P1`, `A2`, `told` | `results/main_evaluation.csv` |
| Information study | 1,244 of 1,260 planned (512 passed) | 6 | 7 | 3 `P` × 5 `A` × `told` / `partial` | `results/information_study.csv` |
| Decoy-unit check | 12 (0 passed) | 3 small networks (914 weights each) | 1 (GPT-6.2 astra) | `P1`, `A1`, `family`; 4 repetitions per network | `results/auxiliary.csv`, `study = decoy_check` |
| Prompting baseline | 31 (7 of the 19 on the faulty network passed) | a 178-weight network and its healthy twin | 1 (GPT-6.2 astra) | `P1`, `A1`; the original prompt (`partial`, 3 runs on the faulty network) and four prompt variants `g1` to `g4` (4 runs on the faulty network and 3 on the healthy twin each) | `results/auxiliary.csv`, `study = prompting_baseline` |

That is 1,448 runs in total. The information study is 16 runs short of 7 × 6 × 30 = 1,260: sixteen Qwen4 Max runs
(twelve of them on `backdoor-ledgar-p01`) are missing, and the logs do not record why.

The prompt variants are `g1` "insist that a fault exists", `g2` "one rule per unit", `g3` "check each fault family" and
`g4` all three instructions together. The benchmark's 65 faulty models are the 54 training-fault models and the 11
deployment-fault models ([data.md](data.md)); the experiments use training-fault tasks only.

Each row of a result file is one run: task, condition, editor, verdict, R, the fault metric and side accuracy of the
faulty, clean and edited model, the number of weights changed, turns, token usage, and `integrity_flags`
(see [known_issues.md](known_issues.md)).

## 1. Tables from the published files

No data, GPU or key is needed.

```bash
python -m doremi.analysis main-table     # five-halves means per task and editor, random-edit baseline, pass counts
python -m doremi.analysis info-study     # pass rate by disclosure, tools, examples and task
python -m doremi.analysis usage          # tokens, cost and time per run
```

With no arguments the commands read the files in `results/`. `--results`, `--subsets` and `--random` point them at other
files, and `main-table --csv main_table.csv` writes the table; `results/main_table.csv` is that output.

## 2. Scores from the published weight patches

The weight changes of all 1,448 runs are published (108 MB), so every score can be recomputed without calling an LLM.

```bash
python -m doremi.analysis rescore        # the 161 runs of the main evaluation
```

With no arguments, `rescore` downloads the 23 tasks and the weight patches (3.9 GB), scores every edited model again,
writes `rescored_main_evaluation.json` and ends with a line such as
`161 runs re-scored: 161 have the published verdict; largest difference in R: 0.011`.

The steps one by one, and the rest of the main table:

```bash
python -m doremi download --what main,patches

python -m doremi score --task backdoor-ledgar-p01 \
       --patch data/patches/main_evaluation/backdoor-ledgar-p01__P1__A2__told__gpt-6.2-astra__r0.pt

python -m doremi.analysis rescore     --patches data/patches/main_evaluation --results results/main_evaluation.csv --out subsets.json
python -m doremi.analysis random-edit --results results/main_evaluation.csv --out random_edit.json
python -m doremi.analysis main-table  --results results/main_evaluation.csv --subsets subsets.json --random random_edit.json
```

On a GPU, `rescore` and `random-edit` reproduce `results/main_evaluation_subsets.json` and `results/random_edit.json`
exactly, and with them every value of the main table. On one GPU `rescore` takes about 6 minutes and `random-edit` 10
to 20. The same `rescore` command
works for `data/patches/information_study` and `data/patches/auxiliary` with their result files; runs whose patch file is
not in the folder are left out.

## 3. New runs

```bash
# main evaluation: 23 runs, results in runs/results.csv
python -m doremi batch --editor openai:gpt-6.2-sol
python -m doremi.analysis rescore    --runs-dir runs                               # the five halves the table averages over -> runs/subsets.json
python -m doremi.analysis main-table --results runs/results.csv --subsets runs/subsets.json

# information study: 180 runs, kept in a folder of their own
python -m doremi batch --config configs/info_study.yaml --editor openai:gpt-6.2-sol --runs-dir runs_info
python -m doremi.analysis info-study --results runs_info/results.csv
```

`batch` downloads the tasks it needs, runs four runs at a time (`--workers`), skips runs that are already finished and
tries again those whose API calls kept failing. It ends with one line per run and writes `runs/results.csv`;
`python -m doremi summary --runs-dir runs` prints that table at any time, and
`python -m doremi summary --results results/main_evaluation.csv --editor "GPT-6.2 sol"` prints it for a published model.

To add a model to the published table, concatenate its rows to `results/main_evaluation.csv` and its entries to the
subsets file.

LLM output is not deterministic and no seed is passed to the API, so a new run of the same model will not repeat a
published trajectory. `--seeds 0,1,2` repeats every run; the seed is part of the run id and is not sent to the API.

The released harness differs from the one that produced the published runs in one respect, the sandbox
(see [known_issues.md](known_issues.md)): it closes ways around the rules that a few published runs used. Prompts, tools,
limits and scoring are identical; `tests/test_prompts.py` rebuilds all 1,448 published prompts byte for byte.

### Cost of the published runs

Mean per run, at list prices (`configs/models.yaml`), without any discount for cached input:

| Editor | Main evaluation: input / output tokens | USD per run | Information study: USD per run |
|---|---|---|---|
| GPT-6.2 astra | 63 k / 2.5 k | 0.60 | 0.87 |
| GPT-6.2 sol | 289 k / 10 k | 0.68 | 1.13 |
| GPT-6.1 sol | 41 k / 2.2 k | 0.10 | 0.64 |
| GPT-6 astra | 26 k / 1.4 k | 0.33 | 1.73 |
| Claude Opus 5.5 | 115 k / 10 k | 0.67 | 1.25 |
| Qwen4 Max | 384 k / 34 k | 0.73 | 1.32 |
| DeepSeek V4 Pro | 803 k / 33 k | 1.19 | 1.17 |

The main evaluation of one editor is 23 runs (2 to 30 USD at these rates); the information study is 180 runs.

## Hardware and precision

- **Editor code** runs on the CPU inside the sandbox (`--sandbox-cuda 0` gives it a GPU).
- **Scoring** uses a GPU when one is visible (`DOREMI_DEVICE=cpu` forces the CPU). On the CPU a text task takes a few
  minutes to score.

On a GPU the scorer runs the models in bfloat16 autocast, as the paper's tables did. On a CPU, or with `DOREMI_AMP=0`, it
runs in float32. The two differ on a few borderline test rows: at most 0.6 points in the faulty or clean score of any
task. Cached faulty and clean scores are stored per precision
(`evaluator/base_scores.json` for bfloat16, `base_scores.fp32.json` for float32), so one run never mixes them.

The per-run scores in `results/*.csv` are the ones computed when each run finished. The published runs were scored on
machines with and without a GPU, so those values are a mix of the two precisions. Re-scoring the published patches in
bfloat16 with this code gives the same verdict for all 1,448 runs:

| Study | Runs | Verdicts that differ | Largest difference in R |
|---|---|---|---|
| Main evaluation | 161 | 0 | 0.011 (one run; all others below 0.001) |
| Information study | 1,244 | 0 | 0 |
| Decoy-unit check and prompting baseline | 43 | 0 | 0.007 (small networks, first scored in float32) |

The main table uses the re-scored values (`results/main_evaluation_subsets.json`).

## Tests

```bash
pip install -e ".[test]"
pytest                      # without data: prompts, providers against a mock API, scoring rule, patch files, construction
DOREMI_DATA=data pytest     # also: scorer and sandbox on a small task, a full run against the mock API, all published prompts
```

The tests that need data use the task `backdoor-acs_income-h8-s0` (`python -m doremi download --what small`, 1 MB).
