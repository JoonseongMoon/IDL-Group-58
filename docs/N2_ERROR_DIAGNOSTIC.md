# Exploratory N2 error and calibration diagnostic

Written 13 November 2026, before any number below was computed. Nothing in `runs/final_v1` or `runs/final_v1_scored` changes and no model is trained.

## Status

Exploratory and descriptive. The confirmatory result (N2 worse than A0 by 0.198 Brier and worse than its C2 control by 0.154, MLP, 37 sources) is taken as given. This diagnostic asks where that loss sits. It runs no test and makes no causal decomposition.

## Question

On the same untouched test votes, how do the predictions of the N2 trained MLP differ from those of A0 and of the matched random controls C1(N2) and C2(N2)? Which true preference classes lose, which class does the model predict instead, and how do stated confidence and observed accuracy relate?

## What is computed

Sealed MLP outer test probabilities of four arms: A0 (3 seeds), N2 (3 seeds), C1(N2) and C2(N2) (10 repetitions each). Every quantity is computed per run on one source, averaged over the arm's runs, then averaged over sources with equal weight, as in the confirmatory scorer. Probabilities are never averaged across runs.

1. **By true class** (cooler, no change, warmer). Recall, mean probability given to the true class, Brier score and log loss. A source with no vote of a class is left out of that class's average and the number of sources is reported.
2. **Predicted class shares** against the observed class shares, and the mean predicted probability of each class.
3. **Confusion matrix**, rows normalised within a source (true class by argmax class), averaged over sources that have the true class.
4. **Calibration.** Top label ECE with the scorer's 15 equal width bins, per source and averaged. The share of votes with top probability above 0.9 and the accuracy among them. A reliability curve of observed accuracy against top label confidence, pooled over all test votes and runs of an arm (pooled by vote, so large sources weigh more, which is stated on the figure). Bins with fewer than 50 pooled votes are not drawn.
5. **Overconfident errors.** The share of votes whose true class probability is below 0.05, and the share of the arm's total log loss those votes carry.

## What it cannot show

* It does not prove that miscalibration causes the loss. A recalibration fitted on inner validation predictions would be needed to see how much is recoverable, and those predictions were not stored. Fitting a calibrator on test labels and reporting the gain on the same votes is not done.
* C1(N2) and C2(N2) draw from the complete case pool, so their difference from A0 includes that restriction.
* One model family (MLP). Logistic regression and LightGBM showed the same direction in the confirmatory robustness results but are not broken down here.

## Outputs

`runs/n2_error_diag/by_class.csv`, `confusion.csv`, `calibration.csv`, `reliability_bins.csv`, `n2_error_report.md` and `n2_error_diagnostic.png`, written by `analysis/n2_error_diagnostic.py`, which sits outside the frozen code set.
