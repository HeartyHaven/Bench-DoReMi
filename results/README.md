# Published results

| File | Content |
|---|---|
| `main_evaluation.csv` | 161 runs: 23 tasks × 7 editors under (`P1`, `A2`, `told`) |
| `information_study.csv` | 1,244 of the 1,260 planned runs: 6 tasks × 7 editors × 30 conditions |
| `auxiliary.csv` | 43 runs on small networks: decoy-unit check (`study = decoy_check`, 12 runs) and prompting baseline (`study = prompting_baseline`, 31 runs) |
| `main_evaluation_subsets.json` | every main-evaluation run re-scored from its weight patch: full-set score and the five random halves |
| `random_edit.json` | random-edit baseline of the main evaluation: 384 random edits, five halves each |
| `main_table.csv` | the main table built from the three files above |
| `added_editors.csv` | added after the paper: 137 runs of six more editors (Claude Sonnet 5.5, Claude Fable 5.1, Kimi Pro, Mistral Large 4, Gemini 4 Neon, GLM-5.4) on the 23 main tasks under (`P1`, `A2`, `told`); Mistral Large 4 has no result on `group_missing-compas-g0` |
| `more_architectures.csv` | added after the paper: 192 runs on the 23 main tasks rebuilt on nine more architectures (ViT-B/16, ConvNeXt-Tiny, CLIP ViT-B/32, RoBERTa-base, DeBERTa-v3-base, Qwen3-0.6B, ResNet-MLP, FT-Transformer, TabM), 64 accepted faulty models × GPT-6.2 astra, Claude Opus 5.5 and DeepSeek V4 Pro under (`P1`, `A2`, `told`); the extra column `architecture` names the network and task ids end in `@<architecture>` |

One row of a CSV file is one run; the columns are described in `docs/reproducing.md` and `docs/data.md`. The values in the
CSV files are those computed when each run finished. The two files added after the paper use the same columns; their conversations
and weight edits are not in the Hugging Face dataset, and `python -m doremi.analysis` does not read them. `python -m doremi.analysis` rebuilds every table from these files.
