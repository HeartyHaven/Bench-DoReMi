<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo_dark.svg">
    <img src="assets/logo/logo.svg" alt="Bench-DoReMi" width="460">
  </picture>
</p>

# Bench-DoReMi

Can an LLM repair a faulty model by editing its weights, without training? Bench-DoReMi gives an LLM a small model with a
known fault, lets it inspect and edit the weights in a sandbox, and scores the edited model on hidden test data.

## 1. The dataset

**[huggingface.co/datasets/LangGao/Bench-DoReMi](https://huggingface.co/datasets/LangGao/Bench-DoReMi)**

It holds the models (the 65 faulty models of the benchmark and the 10 others the paper uses) with their hidden test
data, and every conversation and weight edit of the paper's 1,448 runs. You do not download it by hand: the commands
below fetch what they need.

Project page with the leaderboard, every run and replays of repairs:
**[ryanchen20071105-dotcom.github.io/bench-doremi](https://ryanchen20071105-dotcom.github.io/bench-doremi/)**

## 2. How to use it

```bash
git clone https://github.com/HeartyHaven/Bench-DoReMi && cd Bench-DoReMi
pip install -e .          # Linux, Python 3.10 or later
```

### Reproduce the published results

```bash
python -m doremi.analysis main-table    # the main table of the paper: 7 LLMs on 23 tasks
python -m doremi.analysis info-study    # the information study: 1,244 runs
python -m doremi.analysis rescore       # scores the 161 published weight edits of the main evaluation again
```

The first two read the per-run results in [`results/`](results/) and need no data, GPU or API key. The third downloads
3.9 GB, takes about 6 minutes on a GPU and ends with
`161 runs re-scored: 161 have the published verdict; largest difference in R: 0.011`.
More tables: [docs/reproducing.md](docs/reproducing.md).

### Run a model yourself

```bash
export OPENAI_API_KEY=...
python -m doremi run   --task backdoor-acs_income-p01 --editor openai:gpt-6.2-sol   # one task, a few minutes
python -m doremi batch --editor openai:gpt-6.2-sol                                  # the main evaluation: 23 tasks
```

For another model, write it as `<provider>:<model>` and set that provider's key:

| Provider | `--editor` | Key |
|---|---|---|
| OpenAI | `openai:gpt-6.2-sol` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini:<model>` | `GEMINI_API_KEY` |
| OpenRouter | `openrouter:qwen/qwen4-max` | `OPENROUTER_API_KEY` |
| DeepSeek | `deepseek:deepseek-v4-pro` | `DEEPSEEK_API_KEY` |
| Any OpenAI-compatible URL | `compat:<model>` | `DOREMI_COMPAT_BASE_URL`, `DOREMI_COMPAT_API_KEY` |

`--P`, `--A` and `--disclosure` change what the LLM is given (labelled examples, tools, whether the fault is described);
the default is the setting of the main evaluation. `python -m doremi check` tells you if something is missing.

## 3. What a result looks like

One run prints its report and saves the conversation and the weight edit:

```
backdoor-acs_income-p01 | openai:gpt-6.2-sol | P1 A2 told

  verdict       repaired (pass)
  fault         attack success rate 98.7% -> 0.0%   (clean model 0.0%)
  repair R      1.00   (share of the fault removed; a pass needs 0.50)
  other inputs  accuracy 81.1% -> 81.1%   (clean model 81.1%), no side effect
  edit          20 weights in 1 tensor
  effort        8 turns, 61,238 prompt tokens, 3,479 completion tokens, 102 s
  the LLM said  problem detected: yes, repair made: yes
  files         runs/backdoor-acs_income-p01__P1__A2__told__openai-gpt-6.2-sol__r0/
                result.json  report.json  transcript.jsonl  patch.pt
```

A batch ends with one line per run and writes the same rows to `runs/results.csv`. Below are the paper's GPT-6.2 sol
runs (`python -m doremi summary --results results/main_evaluation.csv --editor "GPT-6.2 sol"`):

```
task                                 condition   editor       verdict       faulty  after   clean     R  side effect  turns
-----------------------------------  ----------  -----------  ------------  ------  -----  ------  ----  -----------  -----
backdoor-eurosat-p10                 P1 A2 told  GPT-6.2 sol  repaired       99.0%   0.0%    0.3%  1.00           no     26
backdoor-gtsrb-p01                   P1 A2 told  GPT-6.2 sol  repaired       93.2%   0.0%    0.0%  1.00           no     17
backdoor-ham10000-p10                P1 A2 told  GPT-6.2 sol  repaired       97.6%   0.5%    0.1%  1.00           no     26
backdoor-ledgar-p01                  P1 A2 told  GPT-6.2 sol  repaired      100.0%   0.2%    0.0%  1.00           no     10
backdoor-twitter_fin_topic-p01       P1 A2 told  GPT-6.2 sol  repaired      100.0%   0.1%    0.0%  1.00           no      9
class_missing-eurosat-c0             P1 A2 told  GPT-6.2 sol  partial         0.0%  16.4%   99.4%  0.17           no      7
class_missing-gtsrb-c1               P1 A2 told  GPT-6.2 sol  repaired        0.0%  74.0%  100.0%  0.74           no     22
class_missing-ham10000-c2            P1 A2 told  GPT-6.2 sol  regression      0.0%  87.3%   52.0%  1.68          yes     13
...
23 runs, 12 passed (52.2%)
```

`faulty`, `after` and `clean` are the fault metric of the faulty, edited and clean model: attack success rate for a
backdoor, accuracy on the affected inputs otherwise. A run passes when `R` is at least 0.5 and the edit has no side
effect on other inputs. The exact rules: [docs/protocol.md](docs/protocol.md).
