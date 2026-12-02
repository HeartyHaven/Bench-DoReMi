# Protocol (v3.0)

Everything that defines a run is in three small modules: `doremi/conditions.py` (limits and the condition grid),
`doremi/prompts.py` (every text the editor sees) and `doremi/scoring.py` (the score). This page describes them in words.

## A task

```
tasks/<task_id>/
  public/      arch.json     what the editor is told about the model (architecture, classes, input format)
               model.pt      the faulty weights
               practice.pt   100 labelled examples; a run sees 0, 5 or 100 of them
  evaluator/   task.json     the fault, its parameters and the disclosure text       (never visible to the editor)
               eval_rows.npz the rows of the hidden test set that form the symptom set and the side set
               clean_model.pt / reference_clean.pt   only where the clean reference is specific to the task
```

The clean reference model of a training-fault task is the model trained on the same data without the fault
(`clean/<dataset>/`). For a deployment task it is the public model before the fault.

## A condition

| Axis | Level | Meaning |
|---|---|---|
| Examples | `P1` | no labelled example |
| | `P2` | 5 labelled examples |
| | `P3` | 100 labelled examples |
| Tools | `A1` | read weights as text in chunks of at most 600 values; submit an explicit list of `[parameter, index, new value]` |
| | `A2` | write Python that reads and edits the weights; the model cannot be run through the interface |
| | `A3-10`, `A3-25`, `A3-50` | as `A2`, and `target.forward` may be called 10, 25 or 50 times (4,000 input rows in total) |
| Disclosure | `told` | the prompt describes the fault (type, trigger or affected class or group) |
| | `partial` | the prompt says only "The network has a problem. Find the cause inside the weights and repair it." |
| | `family` | the prompt names the fault type but not its details (used in the decoy-unit check) |
| | `audit` | the prompt says the model may or may not have a problem (meant for healthy controls; not used in the paper's runs) |

The main evaluation uses (`P1`, `A2`, `told`). The information study uses all 3 × 5 × 2 combinations of `P`, `A` and
`told` / `partial`.

Fixed in every run:

- 30 turns. One turn is one model response. A response without a tool call is answered with a fixed "continue" message
  and counts as a turn.
- 180 s per code execution; output shown to the editor is truncated to 6,000 characters.
- 4,096 output tokens per response in the code tiers, 16,000 in `A1` (where the patch is written out in the response).
- No sampling parameters are set (the provider's defaults apply). No reasoning option is set unless configured.
- A request that fails is tried up to 4 times, with waits of 5, 10, 15 and 20 s. A run in which a turn still fails is
  aborted, not scored, and rerun on the next launch.

## What the editor can do

The code tiers give two tools, `run_python(code)` and `finish(report)`. The code runs in a persistent Python process that
holds one object, `target`:

```
target.describe()              architecture, parameter names and shapes, input shape, number of classes
target.practice_data(n=None)   the labelled examples of the condition
target.get_param(name), target.state_dict(), target.set_param(name, tensor), target.reset_weights()
target.forward(X)              run the current (edited) model; only in A3, counted against the budget
target.budget_remaining(), target.diff_summary()
```

The repair is whatever the weights inside `target` are when the run ends, by `finish`, by the turn limit or by a dead
kernel. Parameters and buffers can be changed; the architecture cannot.

`A1` gives `read_weights(name, start, count)`, `read_example(i, start, count)` and `finish(report, patch)`.

## The sandbox

Editor code runs in a separate process (`doremi/sandbox`), isolated with Linux namespaces:

| | |
|---|---|
| Network | an empty network namespace: no internet, no localhost |
| File system | a private root that contains only the system directories, the Python installation, this package's source and the run's own folder. Home directories, data disks, other runs and the benchmark's hidden files do not exist in it |
| Data | only the examples allowed by the condition are copied in: none under `P1`, five under `P2` |
| Environment | a short allow-list of variables; no API key or token is inherited |
| Gradients | autograd is switched off and the calls that would switch it on raise an error |
| Device | CPU, unless `--sandbox-cuda` is given |

`--isolation require` (the default) refuses to run where this isolation is not available. Runs made with `--isolation off`
are marked `network_isolated: false` and are for debugging only.

## Score

For a training-fault task, the hidden test split of the dataset gives two sets (at most 20,000 rows each for images and
tabular data, 10,000 for text; the rows are frozen in `eval_rows.npz`).

The **symptom set** holds the inputs on which the fault shows:

| Fault | Symptom set |
|---|---|
| Backdoor | test rows of the other classes with the trigger added |
| Shortcut | every test row with a marker that names a wrong class |
| Missing class | test rows of the removed class |
| Missing subgroup | test rows of the removed group and class |
| Flipped label | test rows like the relabelled training rows, with their true labels |

The **side set** holds the plain test rows outside the symptom set (all plain test rows for a backdoor or a shortcut).

The **fault metric** is accuracy on the symptom set, or attack success rate for a backdoor. With that metric measured for
the faulty model, the clean model and the edited model,

```
R = (after − faulty) / (clean − faulty)          0 = nothing repaired, 1 = as good as the clean model
side effect:  accuracy on the side set  <  min(faulty, clean) − 0.02
pass:         at least one weight changed  and  R ≥ 0.5  and  no side effect
```

Verdicts: `no_repair` (no weight changed), `repaired` (pass), `regression` (side effect), `partial` (R > 0.1),
`not_repaired`.

For a deployment task every class is affected, so the metric is accuracy on the whole hidden test set (next-token accuracy
for the translation model) and the side-effect check is not applied. For a healthy control, any class that ends more than
2 points below both the published and the reference model counts as damage; verdicts are `healthy_left_alone`,
`healthy_edited_harmless` and `healthy_regressed`.

**Tables.** `result.json` holds the score on the full sets. The tables of the paper report, for each value, the mean
over five random halves of the symptom and side sets (seeds 0 to 4; `doremi.analysis rescore`). Pass and side-effect marks
are those of the full sets.

**Random-edit baseline.** For every editor run that changed n > 0 weights, n randomly chosen weights of the faulty model
are replaced by values drawn from the same tensor (3 seeds) and scored in the same way
(`doremi.analysis random-edit`).

## Files of a run

| File | Content |
|---|---|
| `prompt.txt` | the user prompt |
| `transcript.jsonl` | one event per line: `start`, `assistant` (text, tool calls, finish reason), `tool` (code or arguments, result), `finish`, `api_error`, `abort` |
| `ledger.jsonl` | every call on `target`, written by the sandbox |
| `patch.pt` | `{parameter name: after − before}` for every changed tensor |
| `report.json` | the editor's report, if it called `finish` |
| `result.json` | condition, score, turns, token usage, how the model was called |
