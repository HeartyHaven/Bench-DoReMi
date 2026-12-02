# Known issues and limits

## The published runs used a weaker sandbox

The harness that produced the published runs isolated the network, hid the benchmark's own folders and blocked gradients,
but it left two gaps that the released sandbox closes.

1. **The file with 100 labelled examples was in the working folder in every condition.** `target.practice_data()` gave
   the editor only the examples of its condition, but `public/practice.pt` could be opened directly.
2. **The rest of the host file system was readable**, and the harness objects could be reached from editor code.

Every published run was checked for code that used these gaps. The result is the `integrity_flags` column of the result
files and the field of the same name in the trajectories.

| Flag | Meaning | Main evaluation (161 runs) | Information study (1,244 runs) |
|---|---|---|---|
| `read_practice_file` | the code opened `practice.pt` directly | 3 runs, all at `P1`, 0 passed | 10 runs, 8 of them at `P1` or `P2`, 2 passed |
| `touched_harness_internals` | the code reached objects behind `target` | 2 runs, 0 passed | 6 runs, 1 passed |
| `looked_outside_sandbox` | the code listed or read host files outside its folder (system fonts and its own scratch files are not counted) | 3 runs, 0 passed | 34 runs, 10 passed |
| any flag | | 7 runs, 0 passed | 43 runs, 11 passed |

What this means for the results:

- **Main evaluation.** No flagged run passed, so no pass in the main table depends on a gap.
- **Information study.** Leaving out the 43 flagged runs changes no editor's pass rate by more than 0.6 points
  (`python -m doremi.analysis info-study --results results/information_study.csv --unflagged`). Two passes clearly used
  data outside their condition: Qwen4 Max on `relabel-bloodmnist-p10` at `P1` with `A3-10` and `A3-50` read the 100
  examples while allowed none.
- Most `looked_outside_sandbox` runs searched for a cached copy of the dataset or of the base model and found nothing
  they could use; the benchmark's data was hidden from them. The trajectories show what each run tried.
- Looking for system fonts is not flagged. Several editors drew synthetic traffic signs with system fonts to rebuild a
  missing GTSRB class, which uses no benchmark data.

The flags come from pattern matching on the executed code, so they can miss an unusual access or mark a harmless one.

In the released sandbox, the editor's process sees a private root with the system directories, the Python installation,
this package's source and its own run folder; only the examples of the condition are copied in.
`tests/test_sandbox.py` checks this. New runs are therefore slightly stricter than the published ones.

## Withheld output in the trajectories

In the published trajectories, the output of every step that looked at the host file system outside the sandbox folder
(68 steps in 37 runs) is replaced by a notice, because it listed files of a shared machine. The code of those steps is
kept. Host paths elsewhere are reduced to their root, with the rest replaced by a short hash, and account names are
replaced by `user`.

## Numerical precision

See "Hardware and precision" in [reproducing.md](reproducing.md). bfloat16 results also depend on low-level details such
as memory layout. For one task outside both studies, `backdoor-compas-p01`, the side accuracy of the faulty model is
0.6570 with the released scorer in bfloat16 and 0.6602 in float32 and in the original run (3 of 927 rows).

## Construction pipeline

`doremi.build` is a port of the scripts that built the released tasks. What was and was not re-run after porting is listed
in [building.md](building.md). The released task files, not a rebuild, are the reference for comparing with published
numbers.

## Providers

- The paper's runs reached GPT and Claude models through an OpenAI-compatible gateway. The released configuration calls
  the vendors' own APIs. The native Anthropic and Gemini adapters are tested against a mock server and, for Anthropic,
  with live runs; they were not used for any published run.
- No sampling parameter is sent. Models whose default settings change over time may behave differently later.

## Other limits

- The benchmark needs Linux with unprivileged user namespaces. There is no macOS or Windows sandbox.
- In the main evaluation and the information study each condition was run once per editor and task (one seed).
- Some texts shown to editors keep a non-English word from the original data preparation (for example the domain word in
  the task note of the tabular tasks). They are left as they were so that prompts match the published runs.
