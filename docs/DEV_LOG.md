# Development log

## 18 October 2026, cloud sandbox

Two CPU cores, no GPU, PyTorch 2.14.1 on CPU. Timings here say nothing about the RTX 5070.

### Checks that passed

| Check | Result |
|---|---|
| Cohort | 83,747 votes, 45 sources (16 F, 16 P, 13 S). Both sha256 hashes match the stage 1 manifest. Group IDs, row counts and F, P, S labels match `16c_campaign_table_provisional.csv` for all 45 sources |
| `selftest_stats.py` | Null rejection rate 0.058 over 400 simulations with 45 sources. Exact and Monte Carlo p values agree for 12 sources. Holm matches a hand computed case |
| `selftest_pipeline.py` | A forced failure in inner fold 2 is logged for the rule, C1 and C2. Those components reuse the A0 component with the same fold, setting and seed index. Other folds are untouched |
| `selftest_scoring.py` | On synthetic predictions only, the scorer finds the built in benefit and harm, H2 and H3 |
| Smoke split | G23 held out (890 votes). Separation checks PASS. 260 MLPs and 345 tabular components trained in 962 s (MLP 810 s, tabular 134 s) |
| Duplicate records | No record is identical across two sources, at thresholds of eight, six or five recorded fields. Rounding values coarsely finds thousands of matches, so the detector works and exact sharing is absent. This is evidence for the provenance gate, not proof that respondents differ |

### Retention on training rows, smoke split, five inner folds

| Rule | Rows removed | Strong sensation votes removed | Sources emptied |
|---|---|---|---|
| R0 | 16 to 20% | 14 to 20% | 10 to 11 (the S sources in the pool) |
| R6 | 6 to 8% | 7 to 10% | 0 to 1. R6 empties G44 (Brown 1995, UK industrial buildings, 77 votes) whenever it is in the pool, because every recorded activity level (2.3 to 3.1 met) lies more than 3 SD above the pooled mean (1.19 met, SD 0.26) |
| R5 | 3 to 4% | 15 to 16% | 0 |
| N2 (after R0) | 56 to 66% | 64 to 72% | 10 to 11 |
| R4 (after R0) | 21 to 23% | 19 to 23% | 10 to 11 |
| R3 | 12 to 15% | 14 to 21% | 0 |
| R1, R2, R7 | under 4.1% each | under 5.5% | 0 |
| N2 with seven sensation classes | 76 to 80% | 85 to 91% | 10 to 11 |

No course rule failed in any inner fold of this split.

### Fixes made during testing

1. **W1 probabilities.** Generalized cross entropy is not a proper scoring rule. Its population minimiser is p proportional to π^(1/(1−q)), which sharpens toward the majority class (with q = 0.7 a true (0.3, 0.5, 0.2) becomes about (0.15, 0.81, 0.04)). Brier score and log loss would penalise W1 for a distortion its loss builds in. W1's probability estimate is now softmax((1 − q) × logits), the inverse of that link, for early stopping, selection and prediction. No parameter is fitted. W1's mean inner validation Brier score was 0.657 with the raw softmax in the smoke split, against 0.539 for A0. A rerun with only A0 and W1 and the link in place gave 0.540 for W1 and 0.539 for A0.
2. An empty course rule list crashed the retention table. Fixed.
3. The sign-flip test now returns no value, rather than a warning, when a contrast has no sources (for example H3 when no F source is present).

### One procedural note

While testing `score_sealed.py` I ran it once on the smoke split's sealed predictions for G23. Those came from smoke models (six epochs, two settings, CPU), not from the protocol models, and nothing was chosen from them. The output was deleted. The scorer is now tested on synthetic predictions only. G23 can stay confirmatory with this note on record, since its confirmatory predictions will come from different models. If Prof. Sawyer prefers the stricter reading, G23 moves to development and the preregistration says so.

## 21 October 2026, cloud sandbox

Same kind of machine, two CPU cores and no GPU. PyTorch 2.14.1 from PyPI (CPU use only), pandas 3.0.5, scikit-learn 1.9.1, LightGBM 4.7.0. Both data hashes match and the cohort check passes (83,747 votes, 45 sources, 16 F, 16 P, 13 S). Changes follow the seventh review round recorded in doc 16 A10.

### Changes

| File | Change |
|---|---|
| `cleanstudy/data.py` | Source cooling label (AC, NV, mixed) and NV vote count in `source_table` |
| `cleanstudy/splits.py` | Inner group scheme v2, F, P, S crossed with the cooling label and residual balancing. v1 kept to reproduce 18 October. `group_balance` for the logs. Row checks allow train only arms |
| `cleanstudy/rules.py` | N2 and N2s matching excludes zero cells (`match_clusters`). Kept counts per class and the zero cell flag go into the fitted info |
| `cleanstudy/run_split.py` | `class_support.csv` for every component. Kept class counts and the zero cell flag in `retention_components.csv`. B1t and B2t arms on the three classifier training groups. Balancing choice per comparator. Control model counts in `timing.csv`. `lgbm_controls` switch for A8 rungs 3 and 4 |
| `cleanstudy/metrics.py` | `clipped_rows`, and a hard cap at 16.12 nats per vote. Before, renormalising after the clip could leave a probability just under 1e-7 and a loss just over the cap |
| `cleanstudy/config.py` | `inner_group_scheme`, `lgbm_controls`, B1t and B2t in the MLP arms |
| `score_sealed.py` | H2m with pointwise intervals, `logloss_clipping.csv`, H1b skipped for a family without controls |
| `project_runtime.py` | Four rung A8 ladder. Rungs 2 and 3 estimated by removing control models per stage |
| `run_all_splits.py` | `--control-reps`, `--no-lgbm-controls` and `--set` for the chosen rung |
| `r5_crosstab.py`, `audit_splits.py` | New, non predictive |
| `selftest_pipeline.py`, `selftest_scoring.py` | Check the class support log, H2m, the clip report and a family without controls |

### Checks that passed

| Check | Result |
|---|---|
| `match_clusters` | Equals exhaustive search over permutations on 3,000 random count tables of size 2 to 5, both when an assignment with no zero cell exists and when none does |
| Old against new N2 matching | One off comparison over all 225 inner folds, same seeds, training rows only. Three class N2 assignment identical in all 225. Seven class N2s assignment changed in 1 of 225, the one fold where the old rule would have assigned a zero cell |
| `selftest_stats.py` | Passed, unchanged |
| `selftest_pipeline.py` | Passed. The forced failure also shows as zero warmer votes and a failure flag in `class_support.csv` |
| `selftest_scoring.py` | Passed on synthetic predictions. H1a finds the built in benefit and harm, H2 and H3 pass, H2m comes out weaker for the three group comparator as built, 270 votes with zero probability on the true class show in the clip report for the MLP N2 runs and none elsewhere, and a LightGBM family without controls runs H1a and skips H1b |
| Mini run, every arm | G23 held out, one epoch, one setting, one control repetition, CPU. 95 ordinary MLPs and 5 W2 models, 225 tabular components, 303 s. Separation checks PASS. Every new output written. Outer predictions sealed and not scored |
| Mini run, rung 3 | LightGBM trained no C1 or C2 component, every other family did |
| `project_runtime.py` | Prints the four rungs, and warns when the measured run used fewer than ten control repetitions |
| Inner group balance (`audit_splits.py`, `runs/audit/group_balance_summary.csv`) | Over all 45 outer splits, v1 against v2. The count of NV only sources differed between groups by up to 6 (mean 2.9) under v1 and by exactly 1 in every split under v2. Mixed and AC counts, up to 5 before and up to 2 after. Group sizes 8 or 9 and F, P, S spread at most 1 under both. Largest over smallest group vote total, maximum 3.57 before and 4.06 after (mean 2.71 and 2.97). Spread of NV vote share, maximum 0.71 before and 0.41 after |
| Rules on every inner fold (`audit_splits.py`, `runs/audit/retention_summary.csv`, `class_support_summary.csv`) | 225 components per rule (45 outer splits × 5 inner folds), training rows only, no model trained. No rule failed and N2 never needed the zero cell fallback. N2 removed 54 to 67% of training rows. Its warmer class kept a median of 3,886 votes but fewer than 500 in 33 of 225 components, the lowest 94 (G16 held out, inner fold 3), so it never triggers the failure rule while nearly emptying warmer in about one fold in seven. C2 matches those counts. Under R0, R5 and R6 every class kept at least 4,957 votes, every C1 repetition at least 2,466. N2s kept at least 1,252 warmer votes |

### Fix made during testing

`selftest_scoring.py` failed its H3 check once B1t and B2t were added to the synthetic arms. The synthetic skill noise had SD 0.01 per run, so the per source Brier difference between two arms built to be equal had SD near 0.009, and H3 on 16 F sources passed its 0.005 margin only by luck. Adding arms shifted the random stream and exposed this. The noise is now SD 0.003. The scorer was not changed.

### R5 composition

Descriptive label statistics over all 45 sources, like the stage 1 class counts. No model was trained.

| Mapped sensation | Votes | Cooler | No change | Warmer |
|---|---|---|---|---|
| −3 | 1,743 | 3.0% | 5.7% | 91.3% |
| −2 | 5,197 | 7.7% | 30.4% | 61.9% |
| −1 | 14,425 | 9.5% | 45.8% | 44.7% |
| 0 | 35,689 | 14.3% | 79.7% | 5.9% |
| +1 | 16,364 | 70.6% | 26.6% | 2.7% |
| +2 | 7,589 | 85.3% | 12.1% | 2.6% |
| +3 | 2,740 | 93.2% | 4.5% | 2.3% |

R5 removes 9.3% of cooler votes, 0.29% of no change votes and 0.45% of warmer votes. Of the +3 votes 1,441 come from naturally ventilated buildings, 629 air conditioned, 626 mixed mode and 44 with no recorded type. They sit in 39 sources. G01 holds 1,027 of them and none asks for no change, which goes to the provenance gate. 115 votes recorded at 2.5 map to +2 and are kept.

### Procedural note

Both mini runs held out G23 again. Their predictions were sealed and never scored, and they came from one epoch models, so G23's status is unchanged from the 18 October note.

### Not run here

The protocol benchmark on the RTX 5070 (`bench5`), which decides the A8 rung.

## 22 October 2026, cloud sandbox

Same kind of machine, two CPU cores and no GPU. Changes follow the eighth review round recorded in doc 16 A11, pending Prof. Sawyer's sign off. The code now has a midterm path (development pool) and a paper path (confirmatory sources) that share every module.

### Changes

| File | Change |
|---|---|
| `cleanstudy/devpool.py`, `dev_pool.json`, `list_sources.py` | New. The development pool is read from a JSON file by group id or publication string, with a `merged_into_dev` list for the provenance merge rule. The file ships empty, because the eight source ids still have to be copied in |
| `run_dev_pool.py`, `score_dev_pool.py` | New. Midterm runner and scorer. The scorer refuses any folder whose outer test is not a development source, leaves out unfinished folders and labels every output as development |
| `reproduce_baseline.py` | New. Haghirad et al. (2024) random forest, random 70/30 split and each development source held out |
| `cleanstudy/stats.py` | `equivalence_test` (two one sided sign-flip tests at ±δ) and `weighted_test`. `family_h1` adds the equivalence p values, Holm adjusted as their own family, and the decision "no meaningful difference" |
| `cleanstudy/metrics.py` | Accuracy, macro F1, top label ECE (15 bins) and `score_block`, which scores one ensemble on one source |
| `cleanstudy/batched_mlp.py`, `cleanstudy/run_split.py` | W2a, the exploratory attention weighter, trained in its own batches. Learned weight diagnostics for W2 and W2a in every split |
| `cleanstudy/config.py` | `dev_fast` preset. W2a in `dev_fast` and `smoke`, not in `protocol` |
| `score_sealed.py` | Skips development sources, H2 noninferiority over sources with at least 30 strong sensation votes plus the all source and vote weighted sensitivities, H1a over sources with at least 200 votes, equivalence in H1a and H1b, `secondary_by_arm.csv` (replaces `logloss_clipping.csv`), the pool hash in `hypotheses.json` |
| `run_all_splits.py` | Skips development sources as outer tests. `--dev-pool none` for all 45 |

### Checks that passed

| Check | Result |
|---|---|
| `selftest_stats.py` | Earlier checks unchanged. Equivalence with 37 sources: a precise null (SD 0.004) gives p below 0.0001, a mean of 0.012 beyond δ gives 0.9999, a noisy null (SD 0.05) gives 0.77. With the true mean on the boundary δ the test rejected in 4.7% of 300 runs. The weighted test equals the plain one with equal weights |
| `selftest_scoring.py` | Synthetic predictions only, with a synthetic eight source pool (G01, G02, G03, G04, G05, G06, G07, G13, not the real pool). The confirmatory scorer skips the eight and scores 37. H1a finds the built in benefit (R5) and harm (N2) and calls the two rules built equal to A0 (R0, R6) "no meaningful difference". H2 noninferiority runs on the 29 of 37 sources with at least 30 strong sensation votes. H3 runs on the 13 confirmatory F sources. The development scorer refuses the folder holding all 45 outer tests, scores the eight development folders alone, ignores an unfinished folder and builds the weight figure from the selected settings only |
| `selftest_pipeline.py` | Passed, unchanged |
| End to end on G01 | `run_dev_pool.py --preset smoke` with a pool file holding only G01, which was already scored as a development source. Separation checks PASS. 270 ordinary MLPs, 10 W2 and 10 W2a models and 345 tabular components in 690 s on two CPU cores. Per model and six epochs, W2a took 11.1 s against 1.7 s for an ordinary MLP and 1.9 s for W2. `score_dev_pool.py` wrote every table and both figures. These are smoke models, so their numbers are not development results |
| `reproduce_baseline.py` | Cohort 18,532 rows from 10 sources (G02, G08, G09, G11, G14, G18, G22, G23, G27, G33). Preference counts cooler 5,684, no change 10,127, warmer 2,721, against the paper's 4,939, 10,002 and 2,873, so the cohorts differ by more than the MV rows. Settings chosen by CV, max_depth 20 and min_samples_leaf 1 (CV accuracy 67.3%). Random 70/30 split, accuracy 66.5% against the paper's 72.4%, macro F1 0.600, Brier 0.447, majority class 54.6%. Oversampling the training part only, 63.7%. Oversampling before the split, the order the paper leaves open, gives about 89%, so that leak would overshoot rather than explain the gap. The held out source branch was exercised on randomly permuted labels only, because G01 has no complete row for the twelve inputs and the other development ids are not in `dev_pool.json` yet |

`reproduce_baseline.py` now always draws `baseline_random_split.png` (accuracy against the majority class and the paper, and the confusion matrix), because with a pool whose development sources all lack complete rows the held out figure has nothing to show. In the sandbox run the forest recalled 56% of cooler, 80% of no change and 37% of warmer votes.

### What the gap to 72.4% means

The reproduction falls 5.9 points short on a cohort that is not the paper's, with different class shares. Plausible causes are the DB II release (the paper predates v2.1 and its class counts differ), the twelve inputs (`t_out_monthly` was assumed for the paper's outdoor temperature, and neither `t_out` nor `t_out_isd` reproduces 17,814 rows either) and tuning details the paper does not give. The midterm should report the reproduction as is, with these differences, and not tune toward 72.4%.

### Not run here

`dev_fast` on the development pool, because the eight ids are not in `dev_pool.json` yet, and the protocol benchmark on the RTX 5070.

## 23 October 2026, first development pool run (RTX 5070)

Run on the project machine with `run_dev_pool.py --preset dev_fast`, all eight development sources (G01, G02, G09, G10, G32, G34, G35, G37). Every split passed the separation checks, no rule component failed and none was replaced by A0. Wall time per split 6.6 to 15.3 minutes (G01 397 s, G37 916 s), 86.4 minutes in all, 73.6 of them in MLP training. An earlier version of this entry said 77 minutes, which was wrong.

### Checks on the results

| Check | Result |
|---|---|
| Rescoring | The sealed predictions were scored again in the cloud sandbox with the same code. Every number in `dev_summary.csv` matched to within 5e-16 |
| Independent pipeline | The teammate's starter code had scored the same eight sources before. Class prior 0.6084 there against 0.6085 here, and the A0 models of each family within 0.003 |
| Skill over the prior | Every model family beats the class prior. Source averaged Brier, prior 0.6085, A0 0.5661 (MLP), 0.5645 (logistic regression), 0.5635 (LightGBM) |

### Figure fixes

`dev_paired_differences.png` now uses the protocol arm order, zooms to the arms within five δ and marks an arm beyond that at the edge with its mean, because N2 (mean −0.188) had squeezed every other arm into the δ band. `random_vs_loso.png` no longer clips its title or overlaps the paper label with the random split label. No number changed.

### Report figures

`make_report_figures.py` redraws the three result figures at the size they are printed in a 5.5 inch column (7 to 9 pt text), from the run outputs only. `reproduce_baseline.py` now stores the random split confusion matrix in `baseline.json`. For an older `baseline.json` the figure script refits the forest with the same seed and settings and checks that it reproduces the stored accuracy before drawing. On the 23 October outputs it did, to 1e-9.

## 23 October 2026, midterm report and repository cleanup

The midterm report is in `docs/midterm/`, built on the course template (`neurips_2019.sty`, unmodified) from the 23 October development results and the three figures of `make_report_figures.py`. Its body is five pages and every number comes from `dev_summary.csv`, `dev_contrasts.csv` and `baseline.json`. Corrections made during review are kept in the text. The δ illustration now starts from the true class probabilities and refers to expected Brier score, the BALt against W2 comparison is reported with its interval and no superiority claim, and the G23 exposure from the 18 October scorer test is disclosed as the one exception to the sealed confirmatory outer tests.

The Korean translation of the proposal was removed, so the English proposal is the only version.

## 12 November 2026, freeze preparation (cloud sandbox)

Two CPU cores, no GPU, PyTorch 2.15.0 on CPU, pandas 3.0.5. Both data hashes match. Changes follow protocol A12, pending Prof. Sawyer's sign off.

### Changes

| File | Change |
|---|---|
| `cleanstudy/batched_mlp.py` | W2f, the attention ablation of W2a (mode `mwnet_feat`). Same 14 vote features, projection, output and seed stream as W2a, no attention layer. `weigh_votes` serves all three weighting networks. Parameter count per network in `timing.csv` |
| `cleanstudy/config.py` | W2a and W2f in the protocol preset, so in `dev_fast` and `smoke` too. `mlp_runs` and `tabular_runs` list every arm run, used by the runner and by the freeze record |
| `cleanstudy/run_split.py` | Trains W2f in its own batches. Writes the configuration, code and data hashes and the git state into `outer_test_sealed.json` and `manifest.json`, and the network sizes into `timing.json` |
| `cleanstudy/provenance.py` | New. Code hash over every pipeline source file with line endings normalised, git commit and state, configuration hash without execution only keys, expected sealed ensembles, and the resume check |
| `cleanstudy/integrity.py` | New. The checks `score_sealed.py` runs before opening anything (protocol A12 item 3). Reads no label |
| `freeze.py` | New. Writes `freeze.json`. Refuses an uncommitted tree |
| `run_all_splits.py` | Configuration only from `freeze.json`. Stops on changed code or a mixed output folder. `--only` for running the splits in parts |
| `run_dev_pool.py` | Stops on a mixed output folder, so the next development run needs a new folder |
| `score_sealed.py` | Requires `--freeze`. Takes margins, rules, sources and permutations from it. Integrity check first, `--check-only` to check without opening. The four weighting comparisons of A12 item 1 with pointwise intervals |
| `score_dev_pool.py` | W2f in the tables and figures, the A12 weighting comparisons in place of the two W2a contrasts |
| `project_runtime.py` | Projects over the confirmatory splits (37) unless `--dev-pool none` |
| `selftest_scoring.py`, `selftest_pipeline.py` | Cover the freeze, the integrity check and W2f |

### Checks that passed

| Check | Result |
|---|---|
| W2f against W2a | For the same seeds the shared parameters start equal. Changing every other vote in a mini batch leaves a W2f weight unchanged and changes a W2a weight. Network sizes 301 (W2), 513 (W2f) and 3,585 (W2a) |
| Tiny real split | G23 held out, one epoch, A0, W2, W2a and W2f. Every arm trained, weight diagnostics written for all three weighting arms, sealed file carries the hashes. Predictions sealed and not scored |
| `selftest_stats.py` | Passed, unchanged |
| `selftest_pipeline.py` | Passed. The forced fallback records also pass the integrity check |
| `selftest_scoring.py` | Synthetic freeze, 127 ensembles per split, 37 confirmatory sources. Decisions as before, the four weighting comparisons have the built in signs, a correctly logged fallback gives a failure rate of 1/37. The integrity check refused, before opening anything, a missing split, a prediction file changed after sealing, a split from another configuration, a missing ensemble, a failed component that was trained instead of replaced, and a development source in the confirmatory folder |
| Freeze to integrity check on real outputs | A one epoch smoke freeze, then `run_all_splits.py --only G08 G11 G45` and `score_sealed.py --check-only`. The three real splits passed every check, and the only problem reported was the 34 splits not run, so nothing was scored. Changing one line of code stopped the runner, and a second freeze with another dropout stopped it from adding splits to the same folder |

### Procedural note

The end to end check held out three confirmatory sources (G08, G11, G45) with one epoch smoke models. Their predictions were sealed and only the label free integrity check read them, so no confirmatory score was seen and their status is unchanged, as with the G23 mini runs of 21 October.

### Fixes after review the same night

A review of the changes found three gaps, all fixed before any freeze.

1. `score_sealed.py` compared the code hashes stored in the sealed files but not its own code, so a scorer edited after the freeze could still run. It now stops, also with `--check-only`, when any pipeline file differs from `freeze.json` (`provenance.frozen_code_diff`, shared with the runner).
2. `freeze.py` refused a dirty tree but let through a tree whose state git could not report (`dirty` None), which the reviewer's environment returned. It now freezes only when git reports the tree clean.
3. The integrity check did not look at `balancing_choice.csv`, and the scorer averages BAL over the seeds it finds, so a missing row would have silently changed a source's balancing score. The check now requires one B1 or B2 choice and one B1t or B2t choice for every seed and nothing else.

`selftest_scoring.py` now also refuses a missing balancing row and a freeze whose scorer code differs. Both self tests passed again, the three real splits from the end to end check passed the balancing check, and `freeze.py` refused a copy with no git state and the sandbox tree with uncommitted files.

### Not run here

The new `dev_fast` run on the development pool with W2f, the protocol benchmark on the RTX 5070, the freeze itself and the confirmatory run.
