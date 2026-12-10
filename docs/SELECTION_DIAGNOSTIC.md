# Exploratory evaluation selection diagnostic

Written 13 November 2026, before any number below was computed. The frozen confirmatory results in `runs/final_v1` and `runs/final_v1_scored` are not changed by this analysis, and no model is trained.

## Status

Exploratory. The question is in the protocol (section 8, "Evaluation selection effect, diagnostic only", and E1), but the aggregation details in this document were fixed after the confirmatory scores had been seen. No hypothesis test is run. Results are reported whichever way they come out.

## Question

One fixed model, the A0 MLP, is scored on every eligible vote of a held out source and again on the votes a cleaning rule would keep. Does choosing which test votes are scored change the score, in which direction and by how much? This shows the effect of test vote selection for these rules on this database. It does not show why other papers report gains from cleaning.

## What is computed

For each of the 37 confirmatory sources and each course rule (R0, R6, R5, N2):

1. **Predictions.** The sealed A0 MLP outer test probabilities, one ensemble per seed (three seeds). Scores are computed per seed and then averaged, as in the confirmatory scorer. Probabilities are never averaged across seeds.
2. **Filters.** Each outer split fitted its rules in five inner folds, on that fold's training and weighting groups. Each of the five fitted filters is applied to the held out source, which gives five subsets of the same test votes. The same A0 predictions are scored on each subset and the five results are averaged within the source. A filter that keeps no vote (or removes no vote) gives no kept (or removed) score, is left out of that average and is counted. Nothing that cannot be computed is entered as zero.
3. **Per source outputs.** Brier score and log loss on all votes, on kept votes and on removed votes, coverage (share of votes kept, averaged over the five filters), vote counts, and the number of filters with a computable kept score and removed score.

## Primary and secondary diagnostic

| Rule | Primary diagnostic | Secondary diagnostic | Uses the test vote's label |
|---|---|---|---|
| R0 | Fixed rule (all five inputs recorded) | Not shown, identical | No |
| R5 | Fixed rule (mapped sensation is not +3) | Not shown, identical | Yes, sensation. Retrospective |
| R6 | Training fitted means and SDs applied to the test source | Means and SDs refitted on the test source | No |
| N2 | Training fitted scaler, clusters and cluster to class assignment applied to the test source | Scaler, clusters and assignment refitted on the test source | Yes, preference. Retrospective |

The primary diagnostic asks which votes of a new source a selection rule learned elsewhere would keep. The secondary diagnostic asks what happens when the test population itself defines who is scored. Neither is a deployable performance. Subsets that use a label (R5, N2) could not be formed before the vote is given and are marked retrospective.

Secondary refits use one fit per source (there are no inner folds on the test side). N2 is refitted on the source's complete case votes with k equal to the number of preference classes present, ten starts and a seed derived from the frozen seed, the source and the string "test_refit". If a source has no complete case vote the secondary N2 subset is empty and its score is not computable.

## Reconstructing the training fitted filters

* **R6.** The fitted mean and SD of each variable are stored for every inner fold in `retention_components.csv` and are applied as stored.
* **N2.** Cluster centres were not stored. The filter is refitted from the frozen code (`cleanstudy.rules.apply_rule`), the same training rows and the same seed, with no classifier training. Each refit is checked against the stored records: total kept, kept per class, the cluster to class assignment and removed votes per source (`retention_by_source.csv`). A refit that disagrees on any of these is not used and is reported, and the cause is examined before anything else. Row level selections were not stored in the original run, so agreement on these counts is the strongest check available and is stated as a limit, not as proof that every row matches.
* Test votes are assigned to the nearest refitted centre after standardising with the training complete case mean and SD. A test vote with a missing input is removed by N2, as in training.

## Aggregation

* Everything is computed within a source first. Source averages give each source equal weight.
* The selection effect of a rule is kept score minus full score, averaged over the sources where the kept score is computable, with the full score taken over **those same sources**. The full score over all 37 sources is shown beside it. The removed minus full contrast is formed the same way over the sources where a removed score is computable.
* Coverage differs by source, so no pooled score is decomposed by an average coverage.
* Uncertainty is a 95% percentile bootstrap over sources (10,000 resamples), pointwise, with no test and no multiplicity control. The five filters of a split are not independent test sources and their spread is reported descriptively (minimum and maximum coverage across the five).

## Outputs

`runs/selection_diag/selection_by_source.csv`, `selection_summary.csv`, `n2_refit_check.csv` and `selection_report.md`, written by `analysis/selection_diagnostic.py`. The script lives outside the frozen code set (`cleanstudy/` and the top level scripts), so the frozen code hash is unchanged.

## Limits stated in advance

* The sign of the effect is not assumed. Kept votes may score better or worse than all votes.
* The diagnostic describes one model family (the MLP) and one training policy (A0).
* It says nothing about a model trained on cleaned data, which the confirmatory H1a and H1b contrasts cover.
