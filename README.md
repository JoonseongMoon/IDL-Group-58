# When does cleaning thermal comfort votes help prediction for unseen sources?

Code for a nested leave one publication out study on the ASHRAE Global Thermal Comfort Database II (v2.1.0). It tests whether the vote cleaning rules used in published DB II work improve thermal preference prediction for studies a model has never seen, how much of any gain is selection, and whether learned per vote weighting beats simple source balancing without deleting any response.

* Proposal: [`docs/proposal/`](docs/proposal/) (PDF with figures, Markdown for reading on GitHub)
* Midterm report (11-785, Group 58): [`docs/midterm/Midterm_Report_Group58.pdf`](docs/midterm/Midterm_Report_Group58.pdf), with its Overleaf source in the same folder
* Analysis protocol with the frozen implementation details (sections 1 to 14, amendments A1 to A11): [`docs/PROTOCOL.md`](docs/PROTOCOL.md). Code comments cite it as "doc 16".
* Development log, with every check run so far: [`docs/DEV_LOG.md`](docs/DEV_LOG.md)

The same code serves the course midterm (CMU 11-785) and the paper. What differs is which sources are held out, which preset runs and which scorer opens the predictions.

| | Midterm | Paper (confirmatory) |
|---|---|---|
| Outer test sources | The 8 development sources in `dev_pool.json` | The other 37 (36 or 35 if the provenance check merges a group with a development source) |
| Training, weighting, validation | The other 44 sources, as in every split | The other 44 sources, development sources included |
| Preset | `dev_fast` (protocol grid, 1 seed, 3 control repetitions, plus the exploratory W2a) | `protocol`, at the runtime rung chosen from the benchmark |
| Runner | `run_dev_pool.py` | `run_all_splits.py` (skips development sources) |
| Scorer | `score_dev_pool.py`. Pointwise intervals, no tests, and the interval width the confirmatory run can expect | `score_sealed.py --confirm-frozen`, once, after the freeze and the preregistration |
| Status of the numbers | Development results, which may inform settings before the freeze | Confirmatory results, never pooled with the development ones |

Outer test predictions are always written to a sealed file with a hash. Each scorer refuses folders that belong to the other path. `score_dev_pool.py` stops if any folder holds a confirmatory outer test, and `score_sealed.py` skips development sources.

The 22 October amendments (protocol A11) are pending the PI's sign off.

## W2f reconstruction for submission

Branch `restore-w2f` starts at `8460e65`. W2f was reconstructed from the requested architecture and the shared W2a input code. The historical commit `553d2485` and tag `freeze-v1` were unavailable in this clone. The original W2f initialization and training trajectory are unverified.

Each vote uses its detached cross-entropy loss, three preference indicators, five standardized inputs (air temperature, relative humidity, air speed, clothing, metabolic rate), then the five corresponding missingness flags. W2f applies a 14 → 32 affine projection, ReLU, and a 32 → 1 affine projection with a sigmoid. The two layers have 480 and 33 trainable parameters including biases. Each raw weight depends only on its own vote. W2, W2f and W2a divide their raw weights by the minibatch mean plus `1e-8` and use the existing virtual classifier update and weighting-group loss.

The smoke preset includes all three learned weighters. The `final_reconstruction` preset enables W2f and W2a alongside the base protocol arms. With the pinned dataset installed, use a fresh output directory because the runner skips completed split folders:

```sh
python run_all_splits.py --data data --out runs/final_reconstruction --preset final_reconstruction --dev-pool dev_pool.json
```

Group 58’s final report (`11785_Final_Report_Group58.pdf`, “Nested source-held-out design” and “Training and batch sampling”) and its supplementary reproducibility table support these settings:

| Setting | Reported value |
|---|---|
| Outer tests | 37 studies (51,532 votes). The eight sources in `dev_pool.json` remain eligible for the inner roles. |
| Inner evaluation | Five rotated components. Average selected components’ probabilities without refitting. |
| Training budget | Three main seeds, ten random-control repetitions, batches of 512 for both training and meta-updates, at most 200 epochs, patience 15. |
| Eight-setting grid | Learning rate {0.001, 0.003}, weight decay {0.0001, 0.01}, dropout {0.1, 0.3}. |
| Meta-update | Virtual learning rate 0.1, meta learning rate 0.001, meta weight decay 0.0001. |

For unrecorded details the preset inherits the implementation at `8460e65`, including the master seed and minibatch RNG conventions. The original W2f initialization, exact final command, hardware flags and byte-for-byte frozen configuration have not been verified. The paper reports 383 ensembles per outer source and a mean W2f minus W2a Brier difference of −0.0011. This reconstruction has only been smoke-tested.

### Smoke verification

Executed from the repository root on CPU with PyTorch 2.9.0:

```sh
python selftest_weighters.py --out runs/reconstruction_smoke
```

The test called the existing `run_outer_split` runner on 264 synthetic votes from 11 sources. It held out one source (24 votes), ran two inner folds and trained six models. All three arms produced finite three-class probabilities summing to one. The Brier score computed from saved probabilities matched the runner output. Each weighter had 12 observed optimizer steps with nonzero gradients and parameter changes, with meta weight decay set to zero. W2f had 513 trainable parameters per model.

| Arm | Mean inner Brier | Synthetic outer Brier |
|---|---:|---:|
| W2 | 0.670118 | 0.662710 |
| W2f | 0.670488 | 0.661608 |
| W2a | 0.669794 | 0.663527 |

In a separate fixed-seed CPU regression check, W2 and W2a each produced predictions identical to the corresponding trainer from `8460e65`. A per-vote check also verified that modifying the other votes left the first vote’s raw W2f weight unchanged. The pinned DB II files were unavailable for this verification.

## Repository layout

```
cleanstudy/            the package
  data.py              DB II loading, hash check, primary cohort, source table and cooling label
  splits.py            inner groups G1 to G5 and the role checks
  rules.py             cleaning rules R0 to R7, N2 and N2s, controls C1 and C2
  batched_mlp.py       many small MLPs trained side by side, W1, W2 (Meta-Weight-Net) and W2a (attention weighter)
  tabular.py           class prior, logistic regression, LightGBM
  run_split.py         one complete outer split
  metrics.py           Brier, log loss, accuracy, macro F1, ECE
  stats.py             sign-flip tests, Holm, equivalence, H1 to H3
  devpool.py           development pool file
  config.py            presets protocol, dev_fast and smoke
fetch_data.py          downloads DB II v2.1.0 and checks its sha256
list_sources.py        prints the 45 sources with their group ids
run_dev_pool.py        midterm runner
score_dev_pool.py      midterm scorer, tables and figures
reproduce_baseline.py  Haghirad et al. (2024) random forest baseline
run_dev_split.py       one outer split, used for the runtime benchmark
project_runtime.py     scales the benchmark to the full run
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
python run_dev_pool.py --data data --out runs\dev --preset dev_fast --cpu-workers 12
python score_dev_pool.py --data data --runs runs\dev --out runs\dev_scored
python reproduce_baseline.py --data data --out runs\baseline --ros --leak-check
```

1. `fetch_data.py` downloads the data and checks the hashes.
2. The three self tests take a few minutes in total. `selftest_scoring.py` runs both scorers on synthetic predictions, so no real outer test is opened.
3. `list_sources.py` prints all 45 sources with their group id, size, F, P or S, cooling label and strong sensation count, and writes `sources.csv`.
4. **`dev_pool.json`** lists the eight sources drawn with seed 2026 (G01, G02, G09, G10, G32, G34, G35, G37) and is committed, since its hash goes into the confirmatory output. Leave `"merged_into_dev"` empty until the provenance check closes. Every script that needs the pool stops with a message if the file is empty, and warns if it does not list eight sources.
5. The smoke run holds out G01 with tiny models, to check the whole path on your machine in a few minutes.
6. The `dev_fast` run holds out each development source in turn. A finished source is skipped, so it can be stopped and restarted. Each split trains 1,400 ordinary MLPs, 40 W2 and 40 W2a models, about a third of a protocol split's MLP fits, so all eight together cost roughly 2.7 protocol splits. `--only G05 G13` runs a subset. Set `--cpu-workers` to the number of physical CPU cores minus two.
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

## Paper, step by step (after the development gates and the preregistration)

```bat
python audit_splits.py --data data --out runs\audit
python r5_crosstab.py --data data --out runs\r5_crosstab
python run_dev_split.py --data data --out runs\bench5 --preset protocol --cpu-workers 12
python project_runtime.py --data data --run5 runs\bench5
python run_all_splits.py --data data --out runs\final --preset protocol --cpu-workers 12
python score_sealed.py --data data --runs runs\final --out runs\final_scored --confirm-frozen
```

1. `audit_splits.py` and `r5_crosstab.py` are non predictive checks (inner group balance, rule retention, the +3 sensation table). They train no model and open no outer test.
2. `bench5` is the runtime benchmark. It holds out the source of median size (G23, 890 votes) and runs the full candidate budget. Its predictions are sealed and not scored.
3. `project_runtime.py` scales the measured split to the outer splits and prints the four rungs of the runtime ladder (protocol A8) against a 48 hour budget.
4. `run_all_splits.py` runs every confirmatory outer split with the frozen settings and can resume. Pass the chosen rung as options (`--control-reps 5`, `--no-lgbm-controls`, `--inner-folds 3`). Development sources are skipped as outer tests and stay in training. `--dev-pool none` runs all 45 as a sensitivity.
5. `score_sealed.py` opens the sealed confirmatory predictions once. H1a and H1b with Holm and the equivalence test within ±δ, C1 with pointwise intervals, H2 (Brier superiority over all sources and strong sensation noninferiority over sources with at least 30 strong sensation votes, both required), H2m with pointwise intervals, H3 on the confirmatory F sources, the sensitivities (whole ensemble fallback, conditional, sources with at least 200 votes, H2 noninferiority over all sources and vote weighted) and `secondary_by_arm.csv`. It refuses to run without `--confirm-frozen`.

## What it runs

| Part | Detail |
|---|---|
| Cohort | Primary cohort, 83,747 votes from 45 publication groups (16 F, 16 P, 13 S) |
| Cooling label | Per source, from the recorded cooling types. AC when every recorded row is air conditioned (11 sources), NV when every recorded row is naturally ventilated (13), otherwise mixed (21) |
| Splits | 44 sources dealt into G1 to G5 by seeded draw, stratified by F, P, S crossed with the cooling label. Inner fold k validates on Gk, weights on Gk+1 and trains on the rest |
| Rules | Course rules R0, R6, R5 and N2 are trained. R1, R2, R3, R4, R7 and N2s are counted for retention only. Thresholds come from each fold's training rows. N2 keeps the cluster to class assignment with the most rows among those with no zero cell |
| Controls | C1 and C2, random deletion matched on retained count (C1) and on source and class mix (C2), ten repetitions in the protocol preset and three in `dev_fast` |
| MLP arms | A0, the four rules, C1, C2, B1, B2, B1t, B2t, W1 (generalized cross entropy, q = 0.7), W2 (Meta-Weight-Net adapted), MT (preference plus ordinal sensation head) and, in `dev_fast` and `smoke` only, W2a. Eight settings each |
| W2a (exploratory) | Same meta objective as W2. The weighting network is a two head self attention layer across the mini batch over 14 features per vote (detached loss, one hot class, the five standardised inputs and their missingness flags), so votes with equal loss can get different weights |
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
| `outer_test_sealed.npz`, `.json` | Outer test probabilities and their hash, not scored |
| `manifest.json` | Configuration, data hashes, library versions, GPU and CPU |

## Workload and memory

The protocol preset trains 4,520 ordinary MLPs (3,200 of them C1 and C2) and 120 W2 models per outer split, in batches of up to 512 models that share each mini batch step, plus 435 components for each tabular model on the CPU. `dev_fast` trains 1,400 ordinary MLPs, 40 W2 and 40 W2a models.

If GPU memory runs out, add `--max-models-per-batch 256`, or `--set "{\"max_attn_models_per_batch\": 20}"` if it happens in the W2a batch. `--tf32` speeds up matrix products at slightly lower precision. Leave it off for the final run unless the benchmark shows it is needed.

## Known limits

* Mini batches and dropout masks come from one random generator per training batch of models, so a model's exact numbers depend on which models share its batch. Reruns of the same configuration reproduce, up to GPU floating point nondeterminism.
* W2 draws meta rows with probability proportional to one over source size, which weights weighting sources equally in expectation rather than in every meta batch. Its weighting network sees only each vote's loss. W2a removes that limit and is exploratory.
* The balance of F, P, S and cooling labels across inner groups is checked by `audit_splits.py` for this cohort, not guaranteed by construction.
* With eight development sources the midterm intervals are wide and the projected confirmatory widths are rough. They are a planning check, not a power analysis.
* The candidate tuning budget, margins, the MT weight and the A11 amendments still need the PI's agreement before freezing.
* The provenance check (ACT2 pair, Honnekeri pair, India groups, Heidari 2014, G01 +3 votes with no "no change") is still open. If it merges a group with a development source, add that group to `merged_into_dev` before any confirmatory test is opened.
