# Data

Everything large is in the Hugging Face dataset [`LangGao/Bench-DoReMi`](https://huggingface.co/datasets/LangGao/Bench-DoReMi)
(13.4 GB). `run`, `batch` and `score` fetch the tasks they need on first use, so no download step is required
(`DOREMI_OFFLINE=1` turns this off). `python -m doremi download` fetches parts of it ahead of time into `$DOREMI_DATA`
(default `./data`).

| `--what` | Content | Size |
|---|---|---|
| `main` (default) | the 23 tasks of the main evaluation, with their test data and clean models | 3.8 GB |
| `info` | the 6 tasks of the information study | 1.3 GB |
| `training` | all 57 training-fault tasks | 8.0 GB |
| `deployment` | the 13 deployment tasks (3.3 GB of it is the translation model) | 5.1 GB |
| `small_mlp` | the 34 small-MLP tasks | 10 MB |
| `all` | every task | 13.2 GB |
| `trajectories` | editor–sandbox trajectories of all published runs | 0.1 GB |
| `patches` | weight patches of all published runs | 0.1 GB |
| `<task id>[,<task id>...]` | single tasks | |

Several entries can be given at once, separated by commas, for example `--what info,patches`.

## Layout

```
tasks.json                       index: task, source, dataset, domain, modality, fault, n_params, main_evaluation, information_study
tasks/<task_id>/public/          arch.json, model.pt (faulty weights), practice.pt (100 labelled examples)
tasks/<task_id>/evaluator/       task.json, eval_rows.npz, base_scores.json, base_scores.fp32.json
                                 deployment tasks: hidden_test.pt, reference_clean.pt instead of eval_rows.npz
                                 small MLPs: clean_model.pt, variant.json
eval_data/<dataset>/             the hidden test split of each dataset (test.pt for images, test.parquet otherwise), meta.json
eval_data/_tokenizer/            the tokenizer of the text models
clean/<dataset>/                 the clean reference model of each dataset (arch.json, model.pt)
trajectories/*.jsonl             one line per published run
patches/<study>/<run_id>.pt      the weight changes of each published run
```

`model.pt` files are plain PyTorch state dicts (`torch.load(path, map_location="cpu")`); `doremi.models.build_model`
builds the matching module from `arch.json`. A training-fault task stores only row numbers (`eval_rows.npz`): the scorer
takes those rows of the dataset's test split and adds the trigger or marker itself.

Task ids: `<fault>-<dataset>-<variant>` for training faults (`p01` = 1 % of the training rows affected, `c13` = class 13,
`g0` = group 0), `backdoor-acs_income-h<width>-s<seed>` for the small MLPs, `real_<model>__<fault>` for deployment
tasks.

## Trajectories

`trajectories/main_evaluation.jsonl` (161 runs), `information_study.jsonl` (1,244) and `auxiliary.jsonl` (178). Each line
is one run:

| Field | Content |
|---|---|
| `run_id`, `study`, `task`, `dataset`, `domain`, `modality`, `fault`, `n_params` | what was run |
| `P`, `A`, `disclosure`, `seed` | the condition |
| `editor`, `editor_id`, `route`, `editor_spec` | the model, how the published run reached it, and how to call it with this repository |
| `verdict`, `passed`, `R`, `side_effect`, `raw_faulty`, `raw_clean`, `raw_after`, `side_faulty`, `side_clean`, `side_after`, `n_params_changed`, `n_tensors_changed` | the score |
| `turns`, `api_calls`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `wall_seconds`, `api_errors` | effort |
| `finished`, `problem_detected`, `repair_made`, `report` | whether the editor called `finish`, and its report (a JSON string) |
| `integrity_flags` | see [known_issues.md](known_issues.md) |
| `system`, `prompt` | the system prompt and the user prompt |
| `messages` | the conversation after the prompt, in order |

Each message is `{role, content, name, tool_calls, finish_reason}`:

- `role: "assistant"`: `content` is the model's text, `tool_calls` a list of `{name, arguments}` with `arguments` as the
  JSON string the model wrote, `finish_reason` as returned by the API;
- `role: "tool"`: `name` is the tool, `content` what the editor saw (output, errors, remaining budget);
- `role: "user"`: the fixed "continue" message sent after a response without a tool call.

```python
from datasets import load_dataset
runs = load_dataset("LangGao/Bench-DoReMi", "trajectories", split="main_evaluation")
r = runs[0]; print(r["run_id"], r["verdict"]); print(r["messages"][0]["tool_calls"][0]["arguments"])
```

Or without any library: `for line in open("data/trajectories/main_evaluation.jsonl"): run = json.loads(line)`.

Only the visible text and the tool calls of each response were recorded, not hidden reasoning. Account names and host
paths that appeared in tool output were removed (see [known_issues.md](known_issues.md)).

## Patches

`patches/<study>/<run_id>.pt` holds `after − before` for every tensor a run changed, with tensors that changed in few
places stored as indices and values. `doremi.scoring.load_patch(path)` returns `{parameter name: dense tensor}`, and
`python -m doremi score --task <task> --patch <file>` scores it. Runs that changed nothing have an empty patch.

## Sources and licences

The task models were trained for this benchmark. The test splits and the labelled examples derive from public datasets,
which keep their own terms:

| Dataset | Domain | Source | Licence recorded with the source |
|---|---|---|---|
| `acs_income` | Finance | US Census ACS PUMS 2018 1-Year, California (ACSIncome recipe of folktables) | US Census Bureau terms (public) |
| `compas` | Justice | ProPublica `compas-scores-two-years.csv` | no licence file; public records |
| `bloodmnist` | Medical | MedMNIST v2 (`albertvillanova/medmnist-v2`) | CC BY 4.0 |
| `ham10000` | Medical | HAM10000 (`marmal88/skin_cancer`) | CC BY-NC 4.0 |
| `medical_abstracts` | Medical | `TimSchopf/medical_abstracts` | CC BY-SA 3.0 |
| `eurosat` | Remote sensing | EuroSAT (`tanganke/eurosat`) | MIT |
| `gtsrb` | Driving | GTSRB (`tanganke/gtsrb`) | no official licence found; research use |
| `ledgar` | Legal | LEDGAR in LexGLUE (`coastalcph/lex_glue`) | CC BY 4.0 |
| `twitter_fin_topic` | Finance | `zeroshot/twitter-financial-news-topic` | MIT |
| `civilcomments` | Content moderation | CivilComments, WILDS split (`pietrolesci/civilcomments-wilds`) | CC0 |
| `cifar10` | General vision | CIFAR-10; pretrained models from `chenyaofo/pytorch-cifar-models` | models BSD-3-Clause |
| `opus-mt-en-tr` | Translation | `Helsinki-NLP/opus-mt-tc-big-en-tr`, two revisions | see the model card |

The licences are listed as recorded when the data was prepared; check the sources before any use beyond research.
Because of HAM10000, the dataset as a whole is for non-commercial use.
