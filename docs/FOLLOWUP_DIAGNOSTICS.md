# Exploratory follow up diagnostics: source influence, F, P and S, learned weights

Written 13 November 2026, before any number below was computed. Nothing in `runs/final_v1` or `runs/final_v1_scored` changes and no model is trained. All three parts are exploratory and descriptive. They read `runs/final_v1_scored/per_source_runs.csv` and the weight logs of the frozen run.

## 1. Source influence (leave one source out of the summary)

For the MLP contrasts H1a (four rules), H1b (four rules), H2 (Brier, and strong sensation log loss over sources with at least 30 strong sensation votes) and H3 (F sources), each confirmatory source is left out of the **summary** in turn and the mean is recomputed. The source stays in every model's training data, so this is not a retrained leave one out experiment and does not address overlap between related sources.

Reported for each contrast: the full mean, the smallest and largest leave one out mean, the source whose removal moves the mean most, and whether the frozen decision rule gives the same decision on every leave one out set. The decision is recomputed with the frozen procedure (sign-flip tests with the frozen seeds and permutation count, Holm within the H1a and H1b families, equivalence within delta, the H2 and H3 margins). These recomputed decisions are a sensitivity display, not new confirmatory tests, and carry no multiplicity control across the leave one out sets.

Contrasts are built exactly as in `score_sealed.py`: an arm's source score is the mean over its runs, and balancing is the per seed choice in `balancing_choice.csv` (already recorded in `per_source_runs.csv`).

## 2. Results by missingness group

Protocol E4 planned H1 to H3 split by F, P and S as exploratory. For each MLP contrast and each group the mean per source difference, the number of sources, the number of sources with a difference beyond plus or minus delta, and a pointwise 95% source bootstrap interval are reported. No test. Groups are small (13 F, 13 P, 11 S among the confirmatory sources), so intervals are wide and a group mean is not a claim about that kind of source in general. H3 is defined on F sources only and is not split.

## 3. Learned weight diagnostics

Each outer split logged, for every W2, W2f and W2a model, the mean normalised weight (mean one within a mini batch) by preference class crossed with strong sensation and by binned training loss, on up to 4,096 training votes per model. Only the setting each run selected on inner validation is used. Within a split, rows are pooled over the selected models weighted by their vote counts. Splits are then averaged with equal weight, and the spread over splits (5th to 95th percentile) is shown.

What the stored summaries allow: the direction and size of the average weight by vote group and by loss. What they do not allow: the effective sample size or any measure of weight concentration, which needs individual weights or their sum of squares. That is stated rather than approximated.

## Outputs

`runs/followup_diag/influence.csv`, `by_missingness_group.csv`, `weights_by_group.csv`, `weights_by_loss.csv`, `followup_report.md` and `learned_weights.png`, written by `analysis/followup_diagnostics.py`, outside the frozen code set.
