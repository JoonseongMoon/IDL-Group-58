# Research proposal. When does cleaning thermal comfort votes help prediction for unseen sources?

Oct 22, 2026 · @Tim

## Summary

This study tests whether the vote cleaning rules used in published ASHRAE Database II work improve thermal preference prediction for studies a model has never seen. It also measures how much of any apparent gain comes from fewer rows, a changed mix of rows or easier test responses.

The data are 83,747 paired sensation and preference votes from 45 publication groups in DB II v2.1.0. Every model is scored on whole held out sources that are never cleaned, and every cleaning rule is compared with random deletion matched on retained count and on source and class mix.

The deep learning question is whether development guided learned weighting beats simple source balancing without deleting any responses. The expected contribution is an evidence based account of when cleaning helps, when its benefit is selection, and what to do instead. Target venue is Building and Environment.

## Background and motivation

Machine learning models of thermal sensation and preference are now routinely trained on the ASHRAE Global Thermal Comfort Database II. DB II pools field studies from many countries, building types and survey protocols, so a model trained on it is meant to serve buildings outside the training data.

Before training, most papers clean the data. Some remove input outliers with range limits, 3 sigma, IQR or Hampel rules. Others remove votes that look inconsistent, such as a warm vote paired with a wish to be warmer, or votes that disagree with a learned cluster.

Cleaning is usually justified as removing error. Yet a filter has no ground truth, and a vote that looks odd may come from a real person in a real building with unmeasured air movement or a different survey wording. If cleaning removes such people unevenly, a model can look better on cleaned test data while serving new buildings worse. It matters most for unusual but genuine responses, such as a strong sensation vote paired with a wish for no change.

## Research gap

Across the 55 papers in our register read in full, none trains a model with and without a cleaning rule and then scores both on sources held out before cleaning. The authors closest to the question name the risk themselves but do not test it.

| Paper | What it showed | What it leaves open |
| --- | --- | --- |
| [Xiong et al. 2024](https://doi.org/10.1016/j.buildenv.2023.111053) | Association rule filtering of subjective votes, with calibration. Section 6 says filtered votes may be genuine and gains may partly come from dropping hard cases. Pooled distributions of six inputs look unchanged after filtering | Share removed, which sources lose votes, and prediction on untouched sources |
| [Zhang et al. 2023](https://doi.org/10.1016/j.buildenv.2023.110155) | 3 sigma, IQR and Hampel rules on air temperature, humidity and air speed. Hampel removed nearly a third of one subset on air speed alone | Filtering happens before a random 70/30 split |
| [Wang et al. 2019](https://doi.org/10.1016/j.buildenv.2019.01.050) | Anomaly detection for unusual preference and acceptability votes | Authors state there is no way to know a true outlier, and give no quantitative validation |
| [Rahmanparast et al. 2025](https://doi.org/10.1016/j.applthermaleng.2025.126556) | Range and IQR filters cut DB II from 107,583 to 55,443 rows | Authors warn this may hurt humid, naturally ventilated buildings, then never test it |
| [Tan et al. 2025](https://doi.org/10.1109/ACCESS.2025.3615311) | Cluster and label matching raises accuracy from 0.60 to 1.00 while deleting almost every hot, cold and warm vote | No train and test split is described, so the score is on the filtered pool |
| [Guo and Aviv 2026](https://doi.org/10.1016/j.buildenv.2026.114426) | Ordinal prediction, calibration and leave one study out over 56 studies, with no filtering | Cleaning is not studied. It is the natural no filter reference |
| [Ma and Tzempelikos 2026](https://doi.org/10.1016/j.buildenv.2025.114170) | About 28% of DB II sensation and preference pairs are inconsistent under their mapping | Treated as individual difference, not error, with no predictive test |
| [Duke, Kowli and Zhou 2026](https://doi.org/10.1016/j.buildenv.2026.114324) | Extreme but acceptable votes argued to be real adaptation. A flagged class may reflect question wording | No external or held out test |

Our own descriptive pilot adds the missing measurement. Published style rules leave pooled temperature and humidity almost unchanged, yet remove about half or more of some single sources (section on preliminary evidence). So a pooled check cannot detect who is removed, and a held out test is needed to see what that removal costs.

## Research questions and hypotheses

The main question is whether cleaning helps prediction for new sources, and why. Three confirmatory hypotheses are tested, each as a signed contrast on the primary metric with a fixed decision rule. Everything else is an exploratory question, reported descriptively.

1. **RQ1, cleaning.** Under source held out evaluation, when does response filtering improve thermal preference prediction, and how much of any benefit comes from fewer rows, a changed mix of rows or easier test responses?
2. **RQ2, learned weighting.** Does development guided learned weighting improve on simple source balancing, without deleting responses, while keeping performance on uncommon response patterns?
3. **RQ3, missing inputs.** How does keeping incomplete rows, instead of dropping them, change which sources are represented and how well models transfer?
4. **RQ4, auxiliary supervision.** Does an ordinal sensation head trained alongside the preference head improve preference prediction?

**Confirmatory hypotheses.** All confirmatory claims use one model, the fixed MLP, because the balancing and weighting arms exist only for it. LightGBM and logistic regression are prespecified robustness checks. Each contrast is a Brier score difference averaged with equal weight over held out sources, and a positive value favours the second arm.

**Decision rules.** Each contrast is tested with a paired sign-flip permutation test over held out sources, Holm corrected within the H1a family and within the H1b family of four rule contrasts (R0 and the three course rules). Superiority means a significant positive mean difference, and harm a significant negative one. Noninferiority means a one sided test rejects a mean difference at or below minus the margin. Anything else is inconclusive, and a noninferiority test that does not reject is never read as inferiority. Source resampled 95% intervals are shown for every contrast and labelled pointwise. Practical relevance is judged against δ, and separate noninferiority margins are fixed for Brier score (m\_B) and log loss (m\_L), all before any outer test opens. The exact procedure is in the implementation appendix.

| Label | Contrast | Decision and meaning |
| --- | --- | --- |
| H1a | A0 minus the rule, for each rule | The effectiveness claim. Does cleaning improve on keeping every eligible vote? Superiority or harm |
| H1b | C2 minus the rule, for each rule (C1 minus the rule beside it) | The explanation. Does the rule add anything beyond random deletion matched on count and on source and class mix? It never replaces H1a, since a rule can beat C2 and still lose to A0 |
| H2 | Balancing (B1 or B2, chosen on inner validation in each fold) minus W2 | Superiority of W2 on Brier score, together with noninferiority within m\_L on preference log loss among strong sensation votes |
| H3 | R0 trained minus all rows trained (median imputation and missingness indicators), on F sources only | Noninferiority within m\_B, with superiority also reported if a one sided superiority test then passes. It compares two whole training pipelines on fully observed sources and does not isolate the value of source diversity |

A mechanism contrast, three group balancing (B1t or B2t, chosen on inner validation) minus W2, is reported beside H2 with pointwise intervals only, outside every test family. It asks how much of W2's difference from balancing comes from its use of the weighting group rather than from training its classifier on fewer sources.

**Exploratory questions.**

- **E1, evaluation selection.** The signed difference between a fixed model's score on the filtered part of a test source and on the whole source, set beside each rule's H1a and H1b contrasts.
- **E2, who is removed and who loses.** For each held out source, its training effect against the share of training votes removed from sources in its own category. Categories are fixed now as cooling mode crossed with Köppen main climate group. Descriptive, not causal.
- **E3, auxiliary supervision.** Preference head alone against preference plus an ordinal sensation head, on the same records and inputs.
- **E4, source kinds.** H1 to H3 split by F, P and S sources, read as heterogeneity, not as an effect of missingness.

Training inclusion and prediction availability are kept apart. Any model can predict for S sources once missing test inputs are imputed, and H3 is tested only on the 16 F sources, which have no missing test inputs. It compares complete case training with all row training under the stated missing data handling. All row training changes sample size, the sources represented, class composition and fitted preprocessing together, so H3 does not isolate the value of source diversity.

## Data and preliminary audit

The primary cohort is 83,747 votes with both sensation and three class preference, from 45 publication groups in [DB II v2.1.0](https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II) (repository commit c527d61, file hashes recorded). The audit was read only and trained no model.

| Cohort | Votes | Groups | Role |
| --- | --- | --- | --- |
| Named publication, curator QA pass, no impossible values | 83,747 | 45 | Primary analysis |
| Rows with no publication string | 1,424 | 2 | Sensitivity only |
| Rows failing the curator QA flag | 701 | 2 | Sensitivity only |
| Integer sensation only | 77,220 | 45 | Sensitivity for rules that use sensation classes |
| Original (not inferred) building IDs | 45,464 | 20 | Building level secondary analysis |
| All four subjective outcomes (Track B) | 18,524 | 12 | Rules that need four outcomes |
| Complete on the five inputs (rule R0) | 68,776 | 32 | Complete case arm |

Preference shares in the primary cohort are 50.3% no change, 32.9% cooler and 16.8% warmer.

**Missingness defines three kinds of source.** Five inputs are used (air temperature, humidity, air speed, clothing, activity), and sources differ in which ones the release contains.

| Group | Groups | Votes | What it means |
| --- | --- | --- | --- |
| F, fully measured | 16 | 29,544 | All five inputs on every row |
| P, scattered gaps | 16 | 42,603 | Some rows miss an input |
| S, absent from the release | 13 | 11,600 | An input is absent from every released row. Activity in 9 groups, air speed 7, clothing 4, humidity 1 |

Dropping incomplete rows removes 17.9% of votes but all 13 S sources. Whether an absent input was never collected or only not released still needs checking against each study's protocol.

**Grouping.** Publication strings stand in for independent field campaigns. Six contributors hold more than one group, giving 36 contributor groups for a coarser sensitivity analysis. DB II's inferred building IDs are split by season (197 of 254 fall into 92 season only groupings), so building level tests use original IDs only. Each source also gets a cooling label from the cooling types recorded on its rows. 11 sources are air conditioned only, 13 naturally ventilated only and 21 mixed, which covers two or more types, mixed mode buildings only, or no recorded type.

**Facts that shape the analysis.**

- One source (Oseland 1998) holds 23.2% of primary votes, so scores are averaged per source and source balanced training is a required baseline.
- Eight sources have a preference class with fewer than 20 votes. They stay in the primary analysis, and only their class specific results are flagged.
- 17 sources contain noninteger sensation values, handled by one fixed mapping and an integer only rerun.
- 17 sources carry subject IDs on most rows, so the source, not the vote, is the unit of inference.

**Provenance checks still open.** Before final splitting, four overlaps are checked against the original papers. They are the two ACT2 progress reports, the two Honnekeri et al. groups, possible shared campaigns among six Indian groups, and the origin of the excluded Heidari 2014 rows. The survey protocol of G01 (Oseland 1998) is also checked, since none of its 1,027 votes at +3 sensation asks for no change. Until then, results are described as publication proxy held out.

## Study design

Every model is scored on one whole source held out at a time, which is never cleaned. Every choice inside a fold is made on unfiltered validation sources, so no method is rewarded for making its own validation data easier.

*Figure: Validation design · one outer split, four source roles. Shown in [the PDF version](Research_Proposal_EN.pdf).*

Only the training sources are ever cleaned. Validation and test sources stay as released for every arm.

**Validation.**

- Outer loop is leave one publication group out over the 45 primary groups. Each outer test source is opened once, after the code is frozen.
- Inside each outer split, sources take four separate roles. Classifier training sources fit the predictor, weighting sources guide learned weights, inner validation sources choose settings, and the outer test source scores the result.
- Every arm gets the same labelled development sources. Ordinary training arms receive the weighting sources as extra training data. The three group balancing arms (B1t, B2t) are the one exception by design, since they match the W2 classifier's training rows.
- Imputers, scalers and filter thresholds are fitted on classifier training sources only. Calibrators are fitted on grouped out of fold predictions, never on fitted predictions.
- The default is a fully nested design over all 45 sources. Study wide choices (which rules, target or methods enter the final run) then use only non predictive information such as retention, class counts and runtime.
- If a predictive study wide choice proves unavoidable, about 8 sources are drawn by seeded draw before any modelling and used for development only. The confirmatory analysis then uses the remaining 37 sources, and any all source result is labelled exploratory. Such a pool must be designated before any predictive inspection and cannot repair a choice already made after looking at all sources.

**Training arms.** Each rule is labelled a rule level reproduction (the published deletion copied as described) or an adaptation (target, features or setting changed). The surrounding preference experiment is always an extension of the source paper.

| Arm | What it does | Source and status |
| --- | --- | --- |
| A0 | Keep all eligible training votes | Reference |
| R0 | Drop rows missing any of the five inputs | Selection on input availability, reported apart from vote rules |
| R1 | Drop sensation and preference that point the same way | Adaptation of Ma and Tzempelikos 2026 and Duke et al. 2026 |
| R2 | Drop "no change yet unacceptable" | Adaptation of Duke et al. 2026, rows with acceptability only |
| R3 | Range limits on the five inputs, each tested where recorded | Adaptation of Rahmanparast et al. 2025, built for computed PMV |
| R4 | IQR on distance to the sensation class centroid | Adaptation of a Tan et al. 2025 baseline |
| R5 | Drop every +3 vote | Reproduction of the Hu et al. 2019 deletion. It truncates the +3 sensation category, and 93.2% of those votes ask for cooler |
| R6 | 3 SD on air speed, activity, clothing, outdoor and globe temperature, each tested where recorded | Reproduction of the Soleimanijavid and Konstantzos 2026 rule |
| R7 | 3 SD on air temperature within each sensation class | Reproduction of the AutoTherm rule |
| P7 | 3 sigma, IQR and Hampel on air temperature, humidity, air speed | Reproduction of Zhang et al. 2023 |
| N2 | Cluster and label matching | Adaptation of Tan et al. 2025, which used seven class sensation and 12 features. Its matching, including the exclusion of zero cells, is reproduced |
| MARM | Association rule filter | Reproduction of Xiong et al. 2024, Track B only |
| C1 | Random deletion to each rule's retained count | Control for fewer rows |
| C2 | Random deletion matched within source and preference class | Control for a changed mix |
| B1 | Each vote weighted by one over its source's size, so every source carries equal total weight | Source balancing baseline |
| B2 | Each vote weighted by one over the square root of its source's size, so source totals grow with the square root of size | Tempered balancing, since B1 weights a 73 vote source like a 19,400 vote one |
| B1t, B2t | B1 and B2 trained on the three classifier training groups only, the same rows as the W2 classifier | Mechanism comparator for W2, chosen between on inner validation |
| W1 | No deletion, generalized cross entropy | Robust objective |
| W2 | No deletion, learned per example weights | Deep learning arm |

C1 and C2 use ten repetitions each, one seed per repetition, with the same outer tests and tuning budget as the rule they match.

**Implementation contract, fixed before code freeze.**

- **Sensation classes.** Nearest integer, with exact halves rounded toward neutral, for every rule that uses sensation classes. 2,259 primary votes sit exactly on a half.
- **Missing values.** R3 and R6 test each variable only where it is recorded, so a missing value never triggers removal. R2 touches only rows with acceptability.
- **R4 and N2 include complete case deletion.** Both need all five inputs, so they run as R0 followed by the rule, which matches how N2 was published. Their added effect is measured against R0, with C1 and C2 drawn inside the complete case pool. Their H1a contrast against A0 is reported as the sum of the R0 step and the added step, so an apparent N2 effect is never confused with dropping incomplete sources.
- **N2.** Clusters on the five inputs. Among cluster to class assignments with no zero cell, the one keeping the most rows is chosen, as the paper's text specifies. The primary version matches clusters to preference, and a secondary version to seven class sensation as in the paper.
- **Failed folds.** A rule fails in a fold when, on training data only, it removes every vote of a preference class. Failure rates are reported over all 45 outer folds. The primary comparison falls back to A0 in a failed fold, so every rule is summarised over the same sources, and the primary result evaluates applying the rule and otherwise A0, not the rule alone. Results over successful folds only are reported separately and labelled conditional. A class left with very few votes is not a failure. Its training count is logged for every component and reported beside the results.
- **Two kinds of rule.** Input only rules (R0, R3, R6, P7) define a test subset from inputs alone, so it could be known before a vote is asked. Label based rules (R1, R2, R4, R5, R7, N2, MARM) need the vote itself, so their test subsets are retrospective. The untouched full test source stays primary for both.

**Inner folds and the final predictor.** In each outer split, the 44 development sources are divided by seeded draw into five source groups, G1 to G5, stratified by F, P and S crossed with the source cooling label, with size order inside each stratum. Leftover sources go to the group with the fewest sources, then the fewest of the same F, P or S kind, then the fewest of the same cooling label. Over all 45 outer splits, groups then differ by at most one naturally ventilated only source, against up to six before. Five inner folds rotate the roles so that every group validates once, guides the weights once and trains three times.

| Inner fold | Training groups | Weighting group | Validation group |
| --- | --- | --- | --- |
| 1 | G3, G4, G5 | G2 | G1 |
| 2 | G4, G5, G1 | G3 | G2 |
| 3 | G5, G1, G2 | G4 | G3 |
| 4 | G1, G2, G3 | G5 | G4 |
| 5 | G2, G3, G4 | G1 | G5 |

- W2 fits its classifier on the training groups and its weighting network on the weighting group. B1t and B2t train on the training groups only, like the W2 classifier. Every other arm trains on the training and weighting groups together.
- Each inner model stops early on its own validation group. Settings are chosen per outer split on the mean validation Brier score across the five folds.
- The outer test prediction is the mean of the five inner models' predicted probabilities, a prespecified ensemble. There is no separate refit, and every arm uses identical data roles.
- If the runtime gate requires cuts, control repetitions are reduced before inner folds (A8). Running only folds 1 to 3 is the last rung, and then G5 never validates or weights within that outer split, although the groups are redrawn for every outer split.

## Models and the deep learning component

The deep learning work is one fixed network trained seven ways, so that differences come from the training objective and data, not the architecture. Strong tabular models run alongside, so a neural result is never judged against weak baselines.

**Inputs.** Air temperature, humidity, air speed, clothing and activity, each with a missingness indicator. Clothing and activity are reported or estimated, not sensed, so the inputs are described as environmental and occupant context, not sensor only. Other current votes (sensation, comfort, acceptability) are never inputs in the primary analysis, because at prediction time the preference has not yet been asked.

**Tabular panel.** Class prior, L2 multinomial logistic regression and LightGBM with native missing values, under a fixed preregistered tuning budget.

**Fixed MLP backbone.** Standardised inputs, with missing values set to the median of the rows each model trains on, and missingness indicators, then 128 and 64 units with GELU and dropout, then three logits. AdamW. Early stopping and setting selection for every arm use one metric, the source averaged Brier score on unfiltered inner validation sources.

| Neural experiment | Question it answers |
| --- | --- |
| MLP with training fitted median imputation and missingness indicators | Reference that keeps incomplete records |
| Same MLP after each rule, with C1 and C2 | Does deletion help, and is it the rule or just fewer or different rows |
| Same MLP with source balancing (B1, B2) | How much does rebalancing sources alone help |
| Same MLP with generalized cross entropy | Does an established robust loss give a better trade off |
| Same MLP with learned weights | Does learned weighting beat balancing without deleting votes |
| Same MLP with balancing on the three classifier training groups (B1t, B2t) | How much of W2's difference from balancing comes from its use of the weighting group rather than from fewer training sources |
| Preference head alone against preference plus ordinal sensation head | Does auxiliary supervision help preference |

**Learned weighting.** Meta-Weight-Net (Shu et al. 2019), adapted as follows.

- A small network maps each training vote's loss to a weight between 0 and 1, and weights are normalised to a mean of one within each mini batch.
- The weighting network is updated to minimise log loss on the weighting sources, averaged with equal weight per source, so one large source cannot dominate it.
- Sources rotate through classifier training, weighting and validation roles over five inner folds (three, one and one of five source groups), as set out in the role table under the study design.
- Settings are chosen on the same unfiltered inner validation Brier score as every other arm.

The original method assumes a small clean, balanced meta set, which DB II sources are not. The learned weights therefore mean usefulness for this objective, not whether an occupant answered correctly. At a given network state two votes with the same loss get the same raw weight, so the network cannot tell an unmeasured context from noise among votes of equal loss. It is still not a fixed downweighting of hard votes, since the meta objective can raise or lower weights with loss. Source balance enters through the meta loss, but the classifier objective carries no explicit source weights, which is why B1t and B2t are added.

**Multitask.** Both heads first use the same training records and inputs. Adding records that have only one of the two labels is a separate later experiment.

## Outcomes and analysis

The primary result is the drop in Brier score from cleaning, measured on the same untouched votes of each held out source and averaged with equal weight per source. A positive value means cleaning helped that source.

BS\_s(f) = (1 / n\_s) × Σ over votes i and classes k of (p\_ik − y\_ik)², where y\_ik is 1 for the observed answer and 0 otherwise.

Δ = (1 / S) × Σ over sources s of \[ BS\_s(A0) − BS\_s(cleaned) \]

In words, a source's Brier score is the mean over its votes of the squared distance between the three predicted probabilities and the observed answer. Δ is the mean over sources of the raw trained score minus the cleaned trained score. Here s is a held out source with n\_s votes, k runs over cooler, no change and warmer, and S is 45 under the default nested design (37 if the development pool is used). Log loss and the vote weighted Brier score are the key secondary results. Log loss clips the true class probability at 1e-7, which caps one vote at about 16.12 nats, and the share of votes at the clip is reported per arm, since a finite mean log loss does not show adequate class support.

**Other secondary results.**

- Macro F1, per class recall, reliability curves and expected calibration error with stated binning.
- Preference log loss and per class recall among strong sensation votes (mapped sensation ±2 or ±3), among unacceptable votes where acceptability was recorded, and among uncommon sensation and preference combinations. Strong sensation is not treated as discomfort, since many such votes ask for no change.
- Decision loss for cooler, hold or warmer recommendations under a published cost matrix and a range of cost ratios, scored against the stated preference, so a hot vote that asks for no change counts as no change.
- Retention by source, preference class, climate, cooling type and building type.
- Every result split by source kind F, P and S. These splits describe heterogeneity and do not isolate the effect of missingness.

**Evaluation selection effect.** A fixed model, the A0 trained MLP, is also scored on the filtered part of each test source. The signed difference from its full source score can go either way. Input only rules give subsets that could be known before a vote is asked, while label based rules give retrospective subsets no operator could deploy. Where a rule leaves an empty subset, as R0 does for the 13 S sources, coverage is reported as zero and the effect as undefined, never as zero.

**Uncertainty.** Sources are the units. Every source's paired effect is shown, with leave one source out influence and intervals from resampling sources, plus a contributor level sensitivity. These intervals do not capture the dependence from overlapping training sets across folds, so they are described as source level uncertainty for this design.

**Smallest meaningful difference and margins.** Set before any outer test is opened, from a practical rationale, such as the Brier change that alters the cooler, hold or warmer recommendation for a meaningful share of votes. The noninferiority margins m\_B for Brier score and m\_L for log loss are set the same way and separately, since the two metrics sit on different scales. Development variability only judges whether these differences can be measured. An interval spanning both meaningful benefit and harm is inconclusive, not equivalence. Candidate values and their rationale are in the implementation appendix.

**Gates during development, before outer tests open.**

1. Provenance. One finalised table links publication, campaign, buildings and the grouping decision.
2. Retention. Each rule runs on training folds only, and a rule that removes almost nothing is dropped on retention alone.
3. Class support. Per class counts are recorded for every test source and for the training rows of every component. Sparse classes limit class specific claims but keep the source in the Brier analysis.
4. Runtime. One representative outer fold is benchmarked, then the tuning budget is frozen and the A8 ladder decides what is cut, control repetitions before inner folds.
5. Precision. If the achievable interval is far wider than the meaningful difference, arms are reduced and the amendment recorded. Changing the target to change versus no change is a different question and only enters as a separately justified secondary task.

Once outer tests are opened, the prespecified question is reported whatever the outcome.

## Preliminary evidence

A descriptive pilot on the final primary cohort shows that published rules remove votes very unevenly across sources, so a cleaned training set is shifted, not just smaller. No model was trained.

*Figure: Final primary cohort, DB II v2.1.0 · 8 rules · hardest hit source among those with at least 200 eligible votes. Shown in [the PDF version](Research_Proposal_EN.pdf).*

Shares for R2 are of votes with acceptability, and for R4 of votes complete on the five inputs. R3 and R6 test each input only where it is recorded, and sensation classes use the fixed mapping. These numbers replace an earlier stage 0 pilot, and some moved materially. R5's hardest hit source fell from 41.0% to 9.2% once the final cohort and the fixed mapping were used.

- **Cooling mode.** Seven of eight rules remove more from naturally ventilated buildings than from air conditioned ones, R1 being the exception. R3 removes 18.2% of naturally ventilated votes against 5.4% of air conditioned votes.
- **Strong sensation is not discomfort.** 17,269 primary votes have mapped sensation ±2 or ±3. Of these, 15.8% ask for no change, and 41.7% of the 12,004 that record acceptability call the conditions acceptable. Five of eight rules remove strong sensation votes more often than other votes.
- **Pooled checks miss it.** No rule shifts pooled air temperature by more than 0.14 °C (Kolmogorov Smirnov statistic at most 0.04), the kind of check Xiong et al. 2024 reported, yet R3, R4 and R6 each remove about half or more of at least one source.
- **Complete case deletion is the largest implicit filter.** Dropping incomplete rows removes 17.9% of votes and every vote of all 13 S sources, 8 of which have 200 or more votes. On the seven variables of Bai et al. 2022, the same rule keeps only 8 of 49 publications.
- **R5 truncates the cooler class.** Of 2,740 votes at +3 sensation, 93.2% ask for cooler, 4.5% for no change and 2.3% for warmer. R5 therefore removes 9.3% of all cooler votes against 0.29% of no change and 0.45% of warmer votes.
- **N2 can nearly empty a class without failing.** On the training rows of all 225 inner folds (45 outer splits × 5), N2 removed 54 to 67% of rows and never removed a whole class, yet left fewer than 500 warmer votes in 33 folds (minimum 94, median 3,886). Class support is therefore logged for every component.

## Expected contributions and target venue

The paper contributes evidence on when published cleaning helps a model serve new sources, and on what to do instead when it does not. It is useful whichever way the results fall.

1. **A controlled decomposition.** For each published rule, the training effect on untouched sources is separated from the effect of evaluating on easier responses, with count and composition matched random deletion as controls.
2. **A retention atlas.** Which sources, climates, building types and response patterns each rule removes, linked to prediction on those same kinds of sources.
3. **A tested alternative to deletion.** Whether source balancing, a robust loss or learned weighting gives better probability accuracy without discarding votes, with matched neural and strong tabular models.
4. **Practical guidance.** A recommendation on cleaning, missing inputs and evaluation for anyone training on DB II, with released code and the provenance table.

The target venue is Building and Environment, which published the closest prior work (Wang et al. 2019, Zhang et al. 2023, Xiong et al. 2024, Guo and Aviv 2026). The analysis plan is preregistered on OSF before outer tests are opened. The paper can stand even if LightGBM outperforms the neural models or learned weighting does not help.

## Risks, limitations and claims the study will not make

The main risk is a large table of small, uncertain differences with no explanation. The controls, the per source plots and the retention atlas exist to explain whatever differences appear.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Few independent sources | Wide intervals, especially in Track B with 12 sources | Source level intervals, a precision gate during development, Track B with simple models only |
| Publication strings are not verified campaigns | Overlapping sources could leak between training and test | Provenance table, a merged group sensitivity, "publication proxy held out" wording until checked |
| Compute | Controls alone are about 3,600 outer fits before tuning, each an ensemble of five inner models, so 144,000 MLP fits with eight settings | One fold runtime benchmark, then a fixed ladder that halves control repetitions and drops LightGBM controls before cutting inner folds |
| Rules adapted to a new task | A rule may behave differently than in its paper | Each rule labelled reproduction or adaptation, with deviations reported |
| A rule leaves a class nearly empty without failing | Unstable probabilities for that class, hidden by the zero vote failure rule | Class counts logged for every component, and the share of votes at the log loss clip reported per arm |
| Results that favour no method | A less striking paper | A precise null still answers the question and is preregistered as reportable |

**Claims the study will not make.**

- That removed votes are wrong. No ground truth exists.
- That a strong sensation vote is a discomfort vote. Many ask for no change.
- That learned weights measure an occupant's reliability.
- That the inputs are sensor only, or that an input absent from the release was never measured.
- That differences between F, P and S sources are caused by missingness.
- That 45 publication groups are 45 verified independent studies.
- First grouped, ordinal, calibrated or transfer comfort model. Direct precedents exist.
- Energy savings or control benefit. Nothing here measures them.
- That H3 measures the value of source diversity. It compares two whole training pipelines.
- That a finite mean log loss shows adequate class support.

No author contact, participant data upload or third party submission is part of this plan.

## Timeline and deliverables

The course stage runs to late November and ends with one locked run of the outer tests. The journal extension follows in December.

*Figure: Suggested schedule · dates assume the course stage ends 30 November 2026. Shown in [the PDF version](Research_Proposal_EN.pdf).*

**Course deliverables.** Primary cohort only. A0, R0, three rules (one input rule, one response rule and N2), both random deletion controls, both balancing baselines and their three group versions, the tabular panel and the seven neural experiments, with the primary and key secondary results split by source kind F, P and S.

**Journal extension.** The full rule list, the association rule filter on Track B, contributor and building level sensitivities, integer only and excluded source sensitivities, the full retention atlas, calibration and decision loss. It also adds an IterativeImputer sensitivity on the five permitted inputs fitted inside training folds, a sensitivity that counts fewer than 20 training votes in a class as failure if the support logs call for it, and separately specified comparisons of the rules on a sensation target. Hue Heat (eight laboratories) is a conditional replication after a feasibility check, since its preference scale has seven points and its rounds repeat within people and laboratories.

**Released with the paper.** Analysis code, the provenance table, the retention tables and the preregistration.

## Implementation appendix

Fixed on 18 October 2026 and amended on 21 October (A10), before any outer test is opened. Items marked candidate need agreement with Prof. Sawyer and are frozen once the runtime benchmark has run.

**A1. Tests and multiplicity.** Every contrast is a per source Brier difference d\_s, averaged with equal weight over held out sources. Its p value comes from a paired sign-flip permutation test. With more than 16 sources it uses 100,000 seeded random sign vectors, where p = (1 + number of flipped means at least as extreme as the observed mean) / 100,001. With 16 sources or fewer, as for H3 on the 16 F sources, every sign vector is enumerated and p is exact. Under the null each d\_s is assumed symmetric about zero. Sources are the units and the dependence created by overlapping training sets is ignored, so p values are source level, like the intervals.

| Contrast | Test | Multiplicity | Supported when |
| --- | --- | --- | --- |
| H1a, A0 minus rule, four rules | Two sided | Holm across the four rules at familywise 0.05 | Adjusted p below 0.05. A positive mean is benefit and a negative mean is harm |
| H1b, C2 minus rule, four rules | Two sided | Holm across the four rules, as a separate family | Same as H1a |
| H2, balancing minus W2 | Two sided on Brier score, plus one sided noninferiority on strong sensation log loss shifted by m\_L | None, because both parts must pass (intersection union test) | Brier p below 0.05 with a positive mean, and the shifted log loss test rejects at 0.05 |
| H2m, three group balancing (B1t or B2t) minus W2 | None, pointwise intervals on Brier score and strong sensation log loss | Outside every family | Descriptive mechanism comparison |
| H3, R0 minus all rows, F sources | One sided noninferiority shifted by m\_B, then one sided superiority | Fixed sequence, so superiority is tested only after noninferiority passes | Noninferiority p below 0.05 |

A noninferiority test flips the signs of d\_s + m and asks whether the mean exceeds zero. C1 contrasts, H2m and all exploratory results get pointwise 95% source bootstrap intervals (10,000 resamples, percentile method) and no test. Every interval in the paper is labelled pointwise. An effect that passes its test but is smaller than δ is reported as detectable but below the smallest meaningful difference.

**A2. Seeds and repetitions.** An arm's Brier score for a source is the mean, over the arm's runs, of the Brier score of each run's five model ensemble. Main arms have three seeds. C1 and C2 have ten deletion repetitions with one seed each, or five (repetitions 0 to 4) if the A8 ladder reaches its second rung. Probabilities are never averaged across runs, so controls get no extra ensembling.

**A3. Failed components.** The failure rule in the implementation contract is checked separately in each inner fold, on that fold's training rows. A failed component is replaced by the A0 component from the same inner fold, setting and seed, before settings are chosen, so selection and the outer ensemble both see the replacement. The C1 and C2 components matched to a failed rule component are replaced the same way. Each replacement is logged with its outer fold, inner fold, arm, setting, seed and the class removed. An outer fold counts as failed for a rule when any of its components failed, and failure rates are reported over all 45 outer folds. A sensitivity analysis replaces the whole ensemble with A0 in every failed outer fold, and the conditional analysis keeps only outer folds with no failed component.

**A4. Which rows a rule sees.** A rule and its thresholds are fitted on the rows the arm trains on, before deletion. For ordinary arms these are the training and weighting groups together. W2 is never filtered, and neither are validation groups or the outer test source. Imputation medians and scaling are fitted on the rows each model actually trains on. Missingness indicator weights start at zero, so a model that never saw a missing value predicts from imputed values alone. This prevents an arbitrary response to an unseen indicator value but does nothing about the uncertainty of the imputed value itself.

**A5. Course rules and exact thresholds.** The default course set is R0, R6, R5 and N2.

| Rule | A training row is deleted when | Fitted on |
| --- | --- | --- |
| R0 | Air temperature, humidity, air speed, clothing or activity is missing | Nothing |
| R6 | Any recorded value of air speed, activity, clothing, outdoor temperature or globe temperature lies more than 3 SD from that variable's mean | Mean and SD over the arm's training rows where the variable is recorded |
| R5 | Mapped sensation is +3, which means recorded sensation above 2.5 | Nothing |
| N2 | After R0, its k means cluster (k = 3 on the five standardised inputs, 10 starts) maps to a different preference class than its own vote, under the cluster to class assignment that keeps the most rows among those with no zero cell | Scaler and clusters on the arm's complete case training rows |

The secondary N2 version uses k = 7 and mapped sensation, as in the paper, with the same matching rule.

**A6. Smallest meaningful difference and margins (candidate).** If one model's probabilities were exactly right, the other model's excess Brier score would equal the mean squared distance between their probability vectors. On that scale δ = 0.010 equals moving about 7 percentage points of probability from one class to another on every vote, and m\_B = 0.005 equals about 5 points. m\_L = 0.010 nats is the log loss cost of the same 5 point shift when the two classes involved have probabilities between about 0.2 and 0.33. None of these values uses DB II data.

**A7. Tuning budget (candidate).**

- MLP, every arm. Eight settings, from learning rate 0.001 or 0.003, weight decay 0.0001 or 0.01 and dropout 0.1 or 0.3. Batch 512, at most 200 epochs, patience 15 epochs.
- W2 uses the same eight settings with a fixed weighting network (one hidden layer of 100 units), meta learning rate 0.001 and a virtual step of 0.1. W1 uses q = 0.7. Generalized cross entropy is not a proper scoring rule, since its minimiser is p proportional to π^(1/(1−q)), so W1's probability estimate is softmax((1 − q) × logits), the inverse of that link, for stopping, selection and prediction. Without it, Brier score and log loss would penalise W1 for a sharpening its loss builds in. The link follows from the loss L\_q = (1 − p\_y^q) / q (Zhang and Sabuncu 2018). With true class probabilities η, minimising the expected loss over the simplex gives η\_k p\_k^(q−1) equal to a constant, so p\_k is proportional to η\_k^(1/(1−q)), and its inverse is p^(1−q) renormalised. The inverse is exact only for the population minimiser, so with finite data and early stopping it is a principled correction, not a calibration guarantee, and W1 gets reliability curves and ECE like every arm. Disclosure for the preregistration. The distortion was found while testing the pipeline on the smoke split (G23 held out), where W1's mean inner validation Brier score over 44 development sources was 0.657 with the raw softmax against 0.539 for A0, and 0.540 after the correction, which has no fitted parameter.
- LightGBM. Four settings, from 15 or 63 leaves and at least 20 or 200 rows per leaf, learning rate 0.05, up to 2,000 rounds, with the round count chosen on inner validation Brier score.
- Logistic regression. C of 0.01, 0.1, 1 or 10.

**A8. Runtime decision.** The benchmark runs one complete outer split, holding out the source of median size, on the machine used for the final run (an RTX 5070 GPU with a multicore CPU). Its time scaled to 45 outer splits is the projected total, and the first rung of a fixed ladder that fits within 48 hours is used. 1, everything as specified. 2, C1 and C2 with five repetitions instead of ten, which removes about 35% of the ordinary MLP fits and 46% of the tabular components and makes the Monte Carlo noise in each control score √2 times larger. 3, as 2 with no LightGBM controls. 4, as 3 with only inner folds 1 to 3. Cutting control repetitions first keeps the tuning grid, which affects every arm, and the five fold rotation intact. The choice is recorded before any outer test opens.

**A9. Development run.** The development pipeline scores inner validation groups only. It writes outer test predictions to a sealed file with a hash and does not score them. Inner validation results are fold specific and are not used for any global decision, such as dropping a rule. Non predictive audits of class support and inner group balance over all 45 outer splits train no model and open no outer test.

**A10. Amendments of 21 October.** Each change uses only non predictive information (labels, metadata, rule retention, class counts, runtime) or follows from a derivation, and none was chosen from model performance.

- **H3 estimand.** H3 compares complete case training with all row training under the stated missing data handling, on the 16 fully observed sources. Imputing missing test inputs cannot explain an H3 result, since F sources have none. That issue arises only in the exploratory P and S results (E4).
- **Imputation.** The prespecified baseline is the median of each model's training rows plus indicators whose weights start at zero. An IterativeImputer on the five permitted inputs, fitted inside training folds, is an optional journal sensitivity. The per variable recipe of Nadarajah et al. (2024) is not used, because its clothing model uses thermal preference and its activity model uses TSVavg as predictors, which the prediction time rule excludes. Its R² values (activity 0.13, clothing 0.33, air speed 0.42) measure prediction of the missing variable, not downstream preference performance.
- **Cooling stratification.** Strata are F, P and S crossed with the cooling label (11 air conditioned only, 13 naturally ventilated only, 21 mixed). A plain nine cell block design was rejected, since 44 sources in nine cells leave most cells under five. Balance is set on source counts, not vote shares, because G01 alone holds 9,038 of the 36,017 naturally ventilated votes. The largest over smallest group vote total rises from at most 3.57 to at most 4.06, driven by G01.
- **N2 matching.** Tan et al. (2025, Section III-E-2) select among all cluster to class combinations "the one without zero-value elements and gives the highest number of datapoints". The earlier rule kept the most rows without that exclusion. Rerunning every inner fold with both rules, the three class assignment was identical in all 225 and the seven class assignment changed in 1 of 225. A class kept at one vote satisfies the paper's rule, so its Table 8, where one positive example is left, is consistent with its text.
- **Class support and clipping.** Every trained component logs its class counts after deletion, including every C1 and C2 repetition. The failure definition stays at zero votes, since treating fewer than 20 as failure would evaluate a more protective fallback and hide the damage a rule does.
- **Mechanism comparator.** B1t and B2t cost 240 more MLP fits per outer split, 5.6% of the 4,280 before. Multiplying learned weights by balancing weights would be a different W2 variant and is not added.
- **R5 rationale.** Hu et al. (2019) removed +3 votes because only 31 hot votes came from their own iTCM data, with upper temperatures of 30.6 °C (generic iTCM), 29.9 °C (personal iTCM) and 31.9 °C (their ASHRAE selection). That rationale does not carry over to DB II preference prediction, which is why R5 is described as a truncation of the +3 category.

## References

**Data**

- Földváry Ličina V. et al. (2018). [Development of the ASHRAE Global Thermal Comfort Database II](https://doi.org/10.1016/j.buildenv.2018.06.022). Building and Environment 142, 502–512.
- [ASHRAE Global Thermal Comfort Database II, v2.1.0 repository](https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II).

**Cleaning rules and closest prior work**

- Wang Z. et al. (2019). [The Squeaky wheel: Machine learning for anomaly detection in subjective thermal comfort votes](https://doi.org/10.1016/j.buildenv.2019.01.050). Building and Environment.
- Hu et al. (2019). [Heterogeneous Transfer Learning for Thermal Comfort Modeling](https://doi.org/10.1145/3360322.3360843). Proceedings of ACM BuildSys 2019.
- Bai Y., Liu K., Wang Y. (2022). [Comparative analysis of thermal preference prediction performance in different conditions using ensemble learning models based on ASHRAE Comfort Database II](https://doi.org/10.1016/j.buildenv.2022.109462). Building and Environment 223, 109462.
- Zhang et al. (2023). [Analysis of outlier detection rules based on ASHRAE global thermal comfort database](https://doi.org/10.1016/j.buildenv.2023.110155). Building and Environment.
- Xiong R. et al. (2024). [Calibrating subjective data biases and model predictive uncertainties in machine learning-based thermal perception predictions](https://doi.org/10.1016/j.buildenv.2023.111053). Building and Environment 247, 111053.
- Colley M. et al. (2024). [AutoTherm: A Dataset and Benchmark for Thermal Comfort Estimation Indoors and in Vehicles](https://doi.org/10.1145/3678503). Proceedings of the ACM on IMWUT 8(3), 96.
- Rahmanparast et al. (2025). [A comprehensive method for exploratory data analysis and preprocessing the ASHRAE database for machine learning](https://doi.org/10.1016/j.applthermaleng.2025.126556). Applied Thermal Engineering 273, 126556.
- Tan et al. (2025). [Investigating Data Consistency in the ASHRAE Dataset Using Clustering and Label Matching](https://doi.org/10.1109/ACCESS.2025.3615311). IEEE Access 13, 170307–170324.
- Ma Z., Tzempelikos A. (2026). [Quantifying the consistency and informativity of thermal sensation votes for comfort-driven building control](https://doi.org/10.1016/j.buildenv.2025.114170). Building and Environment 291, 114170.
- Duke, Kowli, Zhou (2026). [Development of a D-centred thermal comfort classification model based on the ASHRAE global thermal comfort database II: an Indian case study](https://doi.org/10.1016/j.buildenv.2026.114324). Building and Environment 293, 114324.
- Soleimanijavid, Konstantzos (2026). [Integrating LDA clustering and autoencoder-based transfer learning for thermal comfort prediction](https://doi.org/10.1016/j.buildenv.2026.114325). Building and Environment 293, 114325.
- Guo H., Aviv D. (2026). [From seven points to probabilities: Ordinal learning for risk-aware thermal comfort prediction](https://doi.org/10.1016/j.buildenv.2026.114426). Building and Environment 295, 114426.
- Guo H. et al. (2026). [Toward smarter HVAC control: Machine learning reveals hidden drivers in thermal comfort databases](https://doi.org/10.1016/j.egyai.2026.100709). Energy and AI 24, 100709.

**Methods**

- Shu J. et al. (2019). [Meta-Weight-Net: Learning an Explicit Mapping For Sample Weighting](https://proceedings.neurips.cc/paper/8467-meta-weight-net-learning-an-explicit-mapping-for-sample-weighting.pdf). NeurIPS 32.
- Zhang Z., Sabuncu M. R. (2018). [Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels](https://arxiv.org/abs/1805.07836). NeurIPS 31.
- Gneiting T., Raftery A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). Journal of the American Statistical Association 102(477), 359–378.
- Varma S., Simon R. (2006). [Bias in error estimation when using cross-validation for model selection](https://link.springer.com/article/10.1186/1471-2105-7-91). BMC Bioinformatics 7, 91.
- Bengio Y., Grandvalet Y. (2004). [No Unbiased Estimator of the Variance of K-Fold Cross-Validation](https://jmlr.org/papers/volume5/grandvalet04a/grandvalet04a.pdf). Journal of Machine Learning Research 5, 1089–1105.
- Guo C. et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf). ICML 2017, PMLR 70.
- Nadarajah et al. (2024). [Identification and application of the best-suited machine learning algorithm based on thermal comfort data characteristic: A data-driven approach](https://doi.org/10.1016/j.jobe.2024.110319). Journal of Building Engineering 95, 110319.
