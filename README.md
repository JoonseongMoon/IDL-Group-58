# When does cleaning thermal comfort votes help prediction for unseen sources?

Code for a nested leave one publication out study on the ASHRAE Global Thermal Comfort Database II (v2.1.0). It tests whether the vote cleaning rules used in published DB II work improve thermal preference prediction for studies a model has never seen, how much of any gain is selection, and whether learned per vote weighting beats simple source balancing without deleting any response.

This checkout contains the original pipeline used for the 37-source final evaluation, including W2f and W2a. The 29 pipeline files and the final configuration match the SHA-256 digests in [freeze.json](freeze.json). The archive records `6e3ecebf` when the code was frozen and `553d2485` in the final split manifests. The earlier [W2f reconstruction](https://github.com/JoonseongMoon/IDL-Group-58/tree/d92d14919bc19bd85b282bf4767d1f9332dc7865) remains available for reference.

* Proposal: [`docs/proposal/`](docs/proposal/) (PDF with figures, Markdown for reading on GitHub)
* Midterm report (11-785, Group 58): [`docs/midterm/Midterm_Report_Group58.pdf`](docs/midterm/Midterm_Report_Group58.pdf), with its Overleaf source in the same folder
* Analysis protocol with the frozen implementation details (sections 1 to 14, amendments A1 to A12): [`docs/PROTOCOL.md`](docs/PROTOCOL.md). Code comments cite it as "doc 16".
* Development log, with every check run so far: [`docs/DEV_LOG.md`](docs/DEV_LOG.md)

The same code serves the course midterm (CMU 11-785) and the paper. What differs is which sources are held out, which preset runs and which scorer opens the predictions.

| | Midterm | Paper (confirmatory) |
|---|---|---|
| Outer test sources | The 8 development sources in `dev_pool.json` | The 37 confirmatory sources in `freeze.json` |
| Training, weighting, validation | The other 44 sources, as in every split | The other 44 sources, development sources included |
| Preset | `dev_fast` (protocol arms and grid, 1 seed, 3 control repetitions) | `protocol`, at the runtime rung chosen from the benchmark, recorded in `freeze.json` |
| Runner | `run_dev_pool.py` | `run_all_splits.py --freeze freeze.json` (confirmatory sources only) |
| Scorer | `score_dev_pool.py`. Pointwise intervals, no tests, and the interval width the confirmatory run can expect | `score_sealed.py --freeze freeze.json --confirm-frozen`, once, after the integrity check passes |
| Status of the numbers | Development results, which may inform settings before the freeze | Confirmatory results, never pooled with the development ones |

Outer test predictions are always written to a sealed file with a hash. Each scorer refuses folders that belong to the other path. `score_dev_pool.py` stops if any folder holds a confirmatory outer test, and `score_sealed.py` skips development sources.

## Repository layout

```
cleanstudy/            the package
  data.py              DB II loading, hash check, primary cohort, source table and cooling label
  splits.py            inner groups G1 to G5 and the role checks
  rules.py             cleaning rules R0 to R7, N2 and N2s, controls C1 and C2
  batched_mlp.py       many small MLPs trained side by side, W1, W2 (Meta-Weight-Net), W2a (attention weighter)
                       and W2f (W2a without attention)
  tabular.py           class prior, logistic regression, LightGBM
  run_split.py         one complete outer split
  metrics.py           Brier, log loss, accuracy, macro F1, ECE
  stats.py             sign-flip tests, Holm, equivalence, H1 to H3
  devpool.py           development pool file
  config.py            presets protocol, dev_fast and smoke, and the list of arm runs
  provenance.py        code, configuration and git record, expected sealed ensembles, resume check
  integrity.py         checks a confirmatory run folder against freeze.json before scoring
fetch_data.py          downloads DB II v2.1.0 and checks its sha256
list_sources.py        prints the 45 sources with their group ids
run_dev_pool.py        midterm runner
score_dev_pool.py      midterm scorer, tables and figures
reproduce_baseline.py  Haghirad et al. (2024) random forest baseline
run_dev_split.py       one outer split, used for the runtime benchmark
project_runtime.py     scales the benchmark to the confirmatory run
freeze.py              writes freeze.json, the record of what the confirmatory run must be
run_all_splits.py      confirmatory runner
score_sealed.py        confirmatory scorer
audit_splits.py        inner group balance and rule retention, no model trained
r5_crosstab.py         sensation by preference table, no model trained
selftest_*.py          checks on simulated numbers and synthetic predictions
make_report_figures.py print sized figures for the midterm report
dev_pool.json          the development pool (G01, G02, G09, G10, G32, G34, G35, G37)
docs/                  proposal, protocol, development log, midterm report
```

Scripts are run from the repository root. The data and every run output stay out of git (`.gitignore`).

## Data

DB II v2.1.0 is not included. `fetch_data.py` downloads `db_measurements_v2.1.0.csv.gz` and `db_metadata.csv` from the database's GitHub repository at commit c527d61 and checks both sha256 hashes against the stage 1 audit. Every run stops if the hashes or the cohort counts (83,747 votes, 45 sources, 16 F, 16 P, 13 S) differ. Use of the data follows the database's own terms, and the paper cites Földváry Ličina et al. (2018).

## Setup

Python 3.12. RTX 50 series cards need a PyTorch build for CUDA 12.8 or newer, and the default `pip install torch` on Windows gives a CPU build.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

The last line should name the GPU and print `(12, 0)` for an RTX 5070. If the pipeline stops with "kernels do not run on this GPU", the installed wheel is too old for the card. On Linux or macOS use `python3 -m venv .venv` and `source .venv/bin/activate`, and the same commands with `/` in paths.

## Midterm, step by step

```bat
python fetch_data.py data
python selftest_stats.py
python selftest_pipeline.py --data data --out runs\selftest
python selftest_scoring.py --data data --tmp runs\selftest_scoring
python list_sources.py --data data
python run_dev_pool.py --data data --only G01 --preset smoke --out runs\dev_smoke
python run_dev_pool.py --data data --out runs\dev_v2 --preset dev_fast --cpu-workers 12
python score_dev_pool.py --data data --runs runs\dev_v2 --out runs\dev_v2_scored
python reproduce_baseline.py --data data --out runs\baseline --ros --leak-check
```

1. `fetch_data.py` downloads the data and checks the hashes.
2. The three self tests take a few minutes in total. `selftest_scoring.py` runs both scorers on synthetic predictions, so no real outer test is opened.
3. `list_sources.py` prints all 45 sources with their group id, size, F, P or S, cooling label and strong sensation count, and writes `sources.csv`.
4. **`dev_pool.json`** lists the eight sources drawn with seed 2026 (G01, G02, G09, G10, G32, G34, G35, G37) and is committed, since its hash goes into the confirmatory output. Leave `"merged_into_dev"` empty until the provenance check closes. Every script that needs the pool stops with a message if the file is empty, and warns if it does not list eight sources.
5. The smoke run holds out G01 with tiny models, to check the whole path on your machine in a few minutes.
6. The `dev_fast` run holds out each development source in turn. A finished source is skipped, so it can be stopped and restarted with the same command, but a folder holding sources from another configuration or other code stops the run, so a changed setup needs a new folder (the 23 October results in `runs\dev` predate W2f, so the next run goes to `runs\dev_v2`). Each split trains 1,400 ordinary MLPs and 40 each of W2, W2a and W2f. `--only G05 G13` runs a subset. Set `--cpu-workers` to the number of physical CPU cores minus two.
7. `score_dev_pool.py` writes the tables and figures for the report (below).
8. `reproduce_baseline.py` reproduces the random forest of Haghirad et al. (2024) on a random 70/30 split, then holds out each development source with the same model. `--ros` adds random oversampling of the training part. `--leak-check` adds oversampling before the split, the order the paper leaves open, as a diagnostic for the gap to 72.4% (it gives about 89%, so it does not explain the gap). Only 10 sources have complete rows for the twelve inputs, so only development sources among them can be held out, and `baseline.json` lists which. No confirmatory source is held out.

### Midterm outputs

| File | Contents |
|---|---|
| `runs\dev_scored\dev_summary.csv` | Per arm, source averaged and vote weighted Brier, log loss, accuracy, macro F1, ECE, Brier skill over the class prior, the difference from A0 of the same model family and how many sources it beats A0 on |
| `runs\dev_scored\dev_contrasts.csv` | H1a, H1b, C1, H2, H2m, H3 and the W2a contrasts on the development sources, with the per source SD, a pointwise bootstrap interval and the 95% half width that SD implies for the confirmatory sources, divided by the margin. A ratio well below 1 means the confirmatory run can separate effects of the margin's size |
| `runs\dev_scored\dev_per_source.csv` | Every arm on every development source |
| `runs\dev_scored\dev_paired_differences.png` | Per source A0 minus arm for the MLP arms, mean and interval, with the ±δ band |
| `runs\dev_scored\w2_weights.png` | Learned weight by training loss and by vote group, W2 against W2a, at the selected settings |
| `runs\dev_scored\dev_report.md` | The tables in one file, labelled as development results |
| `figures_report\*.png` | Print sized versions of the paired difference, learned weight and baseline figures, from `python make_report_figures.py --data data --runs runs --out figures_report` |
| `runs\baseline\baseline_random_split.png` | Always drawn. Random split accuracy against the majority class and the paper's 72.4% (a test run gave 66.5% on 18,532 rows), and the confusion matrix of the reproduced forest |
| `runs\baseline\baseline.json`, `.csv`, `random_vs_loso.png` | Every number above, class counts against the paper's, and accuracy on each held out development source (the figure only when a development source is in the cohort) |

The midterm numbers are development results. They are not pooled with the confirmatory run, and the report should say that eight development sources were held out under the same nested design.

## Run the frozen final evaluation

Use the archived `freeze.json` and a fresh output directory. The runner verifies the code and data hashes before training.

```bat
python fetch_data.py data
python run_all_splits.py --data data --freeze freeze.json --out runs\final --cpu-workers 12
python score_sealed.py --data data --freeze freeze.json --runs runs\final --out runs\final_scored --check-only
python score_sealed.py --data data --freeze freeze.json --runs runs\final --out runs\final_scored --confirm-frozen
```

The runner resumes completed splits and accepts a subset such as `--only G08 G11`. The scorer's `--check-only` mode verifies the confirmatory sources, prediction hashes, expected ensembles and fallback records before scoring. The original benchmark and freeze procedure are documented in [the protocol](docs/PROTOCOL.md).

## What it runs

| Part | Detail |
|---|---|
| Cohort | Primary cohort, 83,747 votes from 45 publication groups (16 F, 16 P, 13 S) |
| Cooling label | Per source, from the recorded cooling types. AC when every recorded row is air conditioned (11 sources), NV when every recorded row is naturally ventilated (13), otherwise mixed (21) |
| Splits | 44 sources dealt into G1 to G5 by seeded draw, stratified by F, P, S crossed with the cooling label. Inner fold k validates on Gk, weights on Gk+1 and trains on the rest |
| Rules | Course rules R0, R6, R5 and N2 are trained. R1, R2, R3, R4, R7 and N2s are counted for retention only. Thresholds come from each fold's training rows. N2 keeps the cluster to class assignment with the most rows among those with no zero cell |
| Controls | C1 and C2, random deletion matched on retained count (C1) and on source and class mix (C2), ten repetitions in the protocol preset and three in `dev_fast` |
| MLP arms | A0, the four rules, C1, C2, B1, B2, B1t, B2t, W1 (generalized cross entropy, q = 0.7), W2 (Meta-Weight-Net adapted), W2a, W2f and MT (preference plus ordinal sensation head). Eight settings each |
| W2a and W2f (secondary) | Same meta objective as W2. W2a's weighting network is a two head self attention layer across the mini batch over 14 features per vote (detached loss, one hot class, the five standardised inputs and their missingness flags), so votes with equal loss can get different weights. W2f has the same features, projection and output and the same initial values, without attention, so each vote is weighed alone. 301, 513 and 3,585 parameters for W2, W2f and W2a |
| Tabular panel | Class prior, L2 logistic regression and LightGBM for A0, rules, C1, C2, B1 and B2 |
| Selection | Each arm run picks the setting with the lowest mean source averaged validation Brier score over the inner folds. The outer prediction is the mean of that setting's inner models |
| Fallback | A rule fails in an inner fold when it removes every vote of a preference class from that fold's training rows. Its components there are replaced by the matching A0 component. Near empty classes are not failures and show in `class_support.csv` |

## Outputs in each run folder

| File | Contents |
|---|---|
| `separation_checks.txt` | PASS and the list of source and row level checks |
| `split_roles.json` | Inner groups, their composition and the roles in each inner fold |
| `retention_components.csv`, `retention_by_source.csv` | Every rule in every inner fold, kept and removed rows by class and by source |
| `class_support.csv` | Preference class counts in the training rows of every trained component |
| `fallback_log.csv` | Failed components and their replacements |
| `inner_validation.csv`, `selection.csv`, `balancing_choice.csv` | Validation scores, chosen settings and the balancing choice per seed |
| `w2_weights_by_group.csv`, `w2_weight_curve.csv` | Mean learned weight of every W2 and W2a model by vote group and by binned training loss |
| `timing.csv`, `timing.json` | Measured seconds per stage and per training batch |
| `cross_source_duplicates.csv` | Records shared across sources, as provenance evidence |
| `outer_test_sealed.npz`, `.json` | Outer test probabilities and their hash, not scored, with the configuration, code and data hashes |
| `manifest.json` | Configuration, data hashes, library versions, GPU and CPU, code hash, git commit and state |

## Workload and memory

The protocol preset trains 4,520 ordinary MLPs (3,200 of them C1 and C2) and 120 each of W2, W2a and W2f per outer split, in batches of up to 512 models that share each mini batch step (40 for W2a), plus 435 components for each tabular model on the CPU. `dev_fast` trains 1,400 ordinary MLPs and 40 each of W2, W2a and W2f.

If GPU memory runs out in the benchmark, add `--max-models-per-batch 256` there and to `freeze.py`, since batch composition changes the numbers and so belongs to the frozen configuration, or `--set "{\"max_attn_models_per_batch\": 20}"` if it happens in the W2a batch. `--tf32` speeds up matrix products at slightly lower precision. Leave it off for the final run unless the benchmark shows it is needed.

## Known limits

* Mini batches and dropout masks come from one random generator per training batch of models, so a model's exact numbers depend on which models share its batch. Reruns of the same configuration reproduce, up to GPU floating point nondeterminism.
* W2 draws meta rows with probability proportional to one over source size, which weights weighting sources equally in expectation rather than in every meta batch. Its weighting network sees only each vote's loss. W2f and W2a see 14 features per vote. W2f minus W2a measures attention together with the interaction between votes and the extra parameters it brings, not one isolated factor.
* The balance of F, P, S and cooling labels across inner groups is checked by `audit_splits.py` for this cohort, not guaranteed by construction.
* With eight development sources the midterm intervals are wide and the projected confirmatory widths are rough. They are a planning check, not a power analysis.
* The provenance check (ACT2 pair, Honnekeri pair, India groups, Heidari 2014, G01 +3 votes with no "no change") is still open. If it merges a group with a development source, add that group to `merged_into_dev` before any confirmatory test is opened.
