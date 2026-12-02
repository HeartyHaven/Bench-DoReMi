# Published results

| File | Content |
|---|---|
| `main_evaluation.csv` | 161 runs: 23 tasks × 7 editors under (`P1`, `A2`, `told`) |
| `information_study.csv` | 1,244 of the 1,260 planned runs: 6 tasks × 7 editors × 30 conditions |
| `auxiliary.csv` | 43 runs on small networks: decoy-unit check (`study = decoy_check`, 12 runs) and prompting baseline (`study = prompting_baseline`, 31 runs) |
| `main_evaluation_subsets.json` | every main-evaluation run re-scored from its weight patch: full-set score and the five random halves |
| `random_edit.json` | random-edit baseline of the main evaluation: 384 random edits, five halves each |
| `main_table.csv` | the main table built from the three files above |

One row of a CSV file is one run; the columns are described in `docs/reproducing.md` and `docs/data.md`. The values in the
CSV files are those computed when each run finished. `python -m doremi.analysis` rebuilds every table from these files.
