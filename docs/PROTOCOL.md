# Working protocol. Does cleaning thermal comfort votes help prediction for unseen sources?

Agreed 16 October 2026 after two review rounds between the team's guidance and the external protocol and PI comments. Revised the same day after a third review, which added a source balancing baseline, corrected the statistical wording in sections 9 and 10, asked for an explicit implementation contract and a runtime benchmark. Revised again on 18 October after a fourth review of the proposal, which fixed the failed fold policy, replaced "strong discomfort" with strong sensation, narrowed the hypotheses, made the nested design the default over a development pool, specified learned weighting and B2, separated input only from label based test subsets, and reran the retention pilot on the final cohort. A fifth review the same evening split H1 into an effectiveness contrast against A0 (H1a) and an explanatory contrast against C2 (H1b), completed the decision rules and margins, made R4 and N2 run after R0, and fixed the inner folds and final predictor. A sixth review approved the protocol and asked for an exact multiplicity procedure, a fallback rule inside the ensemble and frozen numbers, which section 14 adds (18 October). A seventh round on 21 October (three review comments answered with non predictive checks) narrowed the H3 estimand, fixed the cooling stratification of inner groups, the N2 matching rule, class support and clipping logs, a three group balancing comparator for W2 and a new runtime ladder, which A10 records. An eighth round on 22 October made the eight sources already scored the development pool, added an equivalence test for H1, a minimum strong sensation count for the H2 noninferiority part, a small source sensitivity, an exploratory attention weighter, secondary metrics and a baseline reproduction, which A11 records pending Prof. Sawyer's sign off. The external version of this plan is the [proposal](proposal/Research_Proposal_EN.md). This is the plan to implement, not a set of results. Stage 1 numbers come from the 16 October 2026 data audit, whose file hashes and cohort counts `fetch_data.py` and every run check again.

Labels follow the project protocol. **Shown** means a paper demonstrated it. **Author** means its authors state it. **Ours** means our inference.

## 1. Questions

**Main question.** Under source held out evaluation, when does response filtering improve thermal preference prediction, and how much of its apparent benefit comes from reduced sample size, changed population composition or the selection of easier test responses?

**Deep learning question.** Does development guided learned weighting improve on simple source balancing for unseen sources, without deleting responses, while keeping performance on uncommon response patterns?

**Supporting questions.** How does handling missing inputs (versus dropping incomplete rows) change who is in the data and how well the model transfers? Does an auxiliary sensation head help preference prediction?

**Confirmatory hypotheses.** All confirmatory claims use the fixed MLP, since the balancing and weighting arms exist only for it. LightGBM and logistic regression are prespecified robustness checks. Each contrast is a Brier difference averaged with equal weight over held out sources, where a positive value favours the second arm.

**Decision rules.** Each contrast is tested with a paired sign-flip permutation test over held out sources, Holm corrected within the H1a family and within the H1b family of four rule contrasts (R0 and the three course rules). Superiority means a significant positive mean difference, and harm a significant negative one. Noninferiority means a one sided test rejects a mean difference at or below minus the margin. Anything else is inconclusive. Source resampled 95% intervals are shown for every contrast and labelled pointwise. The smallest meaningful difference δ and separate margins for Brier score (m_B) and log loss (m_L) are fixed before any outer test opens. The exact procedure is in section 14.

| Label | Contrast | Decision and meaning |
|---|---|---|
| H1a | A0 minus the rule, for each rule | The effectiveness claim. Does cleaning improve on keeping every eligible vote? |
| H1b | C2 minus the rule, for each rule (C1 minus the rule beside it) | The explanation. Does the rule add anything beyond matched random deletion? Never replaces H1a, since a rule can beat C2 and still lose to A0 |
| H2 | Balancing (B1 or B2, chosen on inner validation per fold) minus W2 | Superiority of W2 on Brier score, with noninferiority within m_L on preference log loss among strong sensation votes |
| H3 | R0 trained minus all rows trained (median imputation and indicators), F sources only | Noninferiority within m_B, with superiority also reported if a one sided superiority test then passes. It compares two whole training pipelines on fully observed sources and does not isolate the value of source diversity (A10) |

**Exploratory questions.** E1 evaluation selection effect beside each rule's H1a and H1b contrasts. E2 per source training effect against the share of training votes removed from sources in the same category (cooling mode crossed with Köppen main climate group), descriptive only. E3 preference head alone against preference plus ordinal sensation head. E4 H1 to H3 split by F, P and S. Training inclusion and prediction availability are kept apart, since any model can predict for S sources once missing test inputs are imputed.

## 2. Why it is open

* **Author.** P9 (Xiong et al. 2024, Section 6) says filtered responses may be genuine and that gains may come from removing hard cases. It compares the pooled distributions of six inputs before and after filtering, but not source composition or prediction on untouched sources.
* **Shown.** P18 (Guo and Aviv 2026) runs ordinal prediction, calibration and leave one study out on DB II with no filtering. It is the no filter reference, not a competitor.
* **Shown.** N2 (Tan et al. 2025) reports accuracy rising from 0.60 to 1.00 after a filter that removes almost every hot, cold and warm vote, scored on the filtered pool.
* **Ours, from the final cohort retention pilot.** No rule shifts pooled air temperature by more than 0.14 °C (KS statistic 0.04 or less), yet R3, R4 and R6 each remove 49 to 58% of at least one source and R0 empties 13 sources. A pooled marginal check cannot detect this.

Suggested wording for the paper. "Xiong et al. reported similar pooled distributions for six input variables after filtering. Whether filtering preserves source composition and predictive performance on untouched source populations remains unresolved."

## 3. Target, prediction time and inputs

* **Primary target.** Three class thermal preference (cooler, no change, warmer).
* **Prediction time.** Before the occupant's preference is asked. Other current votes (sensation, comfort, acceptability) are not inputs in the primary analysis. A survey assisted diagnostic is reported separately and labelled.
* **Primary inputs.** Environmental and occupant context inputs, meaning air temperature, humidity, air speed, clothing and activity, each with a missingness indicator. Clothing and activity are reported or estimated, not sensed.
* **Extensions.** Context (season, cooling type, building type, climate, outdoor temperature) as a separate ablation, since it can encode source. Radiant or globe temperature as a secondary arm.
* Source, building and person IDs are grouping fields, never predictors.

## 4. Data and cohorts

DB II v2.1.0, repository commit c527d61, file hashes in the stage 1 manifest.

| Cohort | Rows | Groups | Use |
|---|---|---|---|
| Preference observed, sensation in [−3, 3] | 85,872 | 49 | Starting point |
| **Primary.** Named publication, curator QA pass, no impossible recorded values | **83,747** | **45** | Main analysis |
| Unknown source rows | 1,424 | 2 | Sensitivity only |
| Curator QA fail rows | 701 | 2 | Sensitivity only |
| Integer sensation only | 77,220 | 45 | Sensitivity for rules that use sensation classes |
| Original (non inferred) building IDs | 45,464 | 20 | Building level secondary |
| Track B, all four subjective outcomes | 18,524 | 12 | MARM and P1 type rules only |

**Three missingness groups (primary cohort).**

| Group | Groups | Rows | Meaning |
|---|---|---|---|
| F, fully measured | 16 | 29,544 | All five inputs recorded on every row |
| P, scattered gaps | 16 | 42,603 | Some rows miss an input |
| S, absent from the release | 13 | 11,600 | At least one input absent from every released row. Activity 9 groups, air speed 7, clothing 4, humidity 1 |

Dropping incomplete rows (R0) keeps 68,776 rows (82.1%) in the 32 F and P groups and removes all 13 S groups. Keeping S groups with imputation and indicators answers a different question, namely prediction for a source whose released data lack an input. Whether such an input was never collected or only not released needs checking against each study's protocol. Results are reported for F, P and S separately as well as pooled, but differences between them also reflect country, building and survey protocol, so they describe heterogeneity and do not isolate the effect of missingness.

**Grouping.** Publication strings are a proxy for independent campaigns, not proof. Six contributors hold more than one group (Brager 4, de Dear 3, Nicol, Kwok, Djamila and Wang 2 each), giving 36 contributor groups for a coarser sensitivity. The two ACT2 progress reports share a program and are flagged. Inferred building IDs are split by season (197 of 254 fall into 92 season only groupings), and regrouping them is not proof of physical buildings, so building level tests use original IDs only. Before final splitting, one finalised table links each publication to its campaign, buildings, any possible shared respondents or records, and the grouping decision. An overlap that cannot be resolved is merged into one group for a conservative sensitivity, and results are then described as publication proxy held out.

**Other facts that shape the analysis.**
* Oseland 1998 alone holds 23.2% of primary rows, so the primary metric averages over sources, not rows, and source balanced training is a required baseline (section 6).
* Eight groups have a preference class with fewer than 20 votes. They stay in the primary analysis, because the Brier score needs no minimum count per class. Only their class specific results are flagged.
* 17 groups contain noninteger sensation values. The preference target is unaffected. Rules that use sensation classes apply the single mapping in the implementation contract (section 6) and are rerun on the integer only cohort.
* 17 groups carry subject IDs on most rows, so repeated responses exist inside sources. The unit of inference is the source.
* Strong sensation is not discomfort. 17,269 primary votes have mapped sensation ±2 or ±3, of which 15.8% ask for no change, and 41.7% of the 12,004 with acceptability call conditions acceptable. They are called strong sensation votes throughout.

## 5. Validation design and data roles

* **Outer loop.** Leave one publication group out over the 45 primary groups. The outer test source is never filtered for the primary result and is opened once, after the code is frozen.
* **Inner loop.** Grouped folds over the remaining sources. Every setting, stopping rule and filter threshold is chosen on **unfiltered** inner validation sources.
* **Four roles inside each outer split.** Classifier training sources (update the predictor), weighting sources (guide the learned weights), inner validation sources (choose settings) and the outer test source (final evaluation). Roles can rotate inside a nested design, but one source never plays two roles in the same fit.
* **Equal information budget.** Ordinary training comparators receive the weighting sources as extra labelled training data, so every arm sees the same labelled development sources. Inner validation sources stay separate for all arms. The three group balancing arms (B1t, B2t) are the exception by design, since they exist to match the W2 classifier's training rows (A10).
* Imputers, scalers and filter thresholds are fitted on classifier training sources only. Calibrators are fitted on grouped out of fold predictions within those sources, never on the classifier's own fitted predictions.
* **Global versus fold specific decisions.** Settings tuned inside each outer training split are fold specific and fine. The default is a fully nested design over all 45 sources, in which decisions that apply to the whole study (which rules, target or methods enter the final run) use only non predictive information such as retention, class counts and runtime. If a predictive global decision cannot be avoided, about 8 sources are drawn by seeded draw before any modelling, stratified by size and by F, P and S, and used for development only. The confirmatory analysis then uses the remaining 37 sources, and any all source result is labelled exploratory. Such a pool must be designated before any predictive inspection and cannot repair a study wide choice made after examining all sources. Freezing code does not by itself remove selection bias.
* **Inner folds and the final predictor.** The 44 development sources of each outer split are divided by seeded draw into five source groups, G1 to G5, stratified by F, P and S crossed with a source cooling label, with size order inside each stratum (A10). Inner fold k validates on Gk, weights on the next group and trains on the other three (fold 1 trains G3 to G5, weights G2, validates G1, and so on round the cycle), so every group validates once, weights once and trains three times. W2 fits its classifier on the training groups and its weighting network on the weighting group. B1t and B2t train on the training groups only. Every other arm trains on training and weighting groups together. Each inner model stops early on its own validation group, settings are chosen on the mean validation Brier score across the five folds, and the outer test prediction is the mean of the five inner models' probabilities, a prespecified ensemble with no separate refit. Running only folds 1 to 3 is the last rung of the runtime ladder in A8, after control repetitions are cut. In that case G5 trains in every fold and never validates or weights within that outer split, although the groups are redrawn for every outer split.
* Neural seeds measure optimisation noise, not independent populations. Three seeds for the main arms. For C1 and C2, each deletion repetition uses one seed, since the repetitions already vary the randomness.
* Track B has only 12 sources, which is too few for four roles. It runs filters with simple models only, with no learned weighting.

## 6. Training arms

Each rule is labelled as a **rule level reproduction** (the published deletion operation copied as described) or an **adaptation** (the operation changed in its target, features or setting). In both cases the surrounding preference prediction experiment is an extension of the source paper, not a replication.

| Arm | What it does | Source and status |
|---|---|---|
| A0 | Keep all eligible training responses | Reference |
| R0 | Drop rows missing any of the five inputs | Selection on input availability, kept separate from vote rules |
| R1 | Drop sensation and preference that point the same way (warm and wants warmer) | Adaptation of P21 and P23 |
| R2 | Drop "no change yet unacceptable" | Adaptation of P23 Z class, rows with acceptability only |
| R3 | Range limits on air temperature, humidity, air speed, clothing, activity, each tested where recorded | Adaptation. P14 built these for computed PMV, not votes |
| R4 | IQR on distance to the sensation class centroid | Adaptation of one N2 baseline |
| R5 | Drop every +3 vote | Reproduction of the P29 deletion. It truncates the +3 sensation category, and 93.2% of those votes ask for cooler (A10) |
| R6 | 3 SD on air speed, activity, clothing, outdoor and globe temperature | Reproduction of the P17 DB II rule |
| R7 | 3 SD on air temperature within each sensation class | Reproduction of the AutoTherm rule |
| P7 rules | 3 sigma, IQR and Hampel on air temperature, humidity, air speed | Reproduction of P7 |
| N2 | Cluster and label matching | Adaptation. N2 matched clusters to seven class sensation using 12 features on complete rows. Its clustering and matching are reproduced, including the paper's exclusion of zero cells (A10), the setting is not |
| MARM | Association rule filter | Reproduction of P9, Track B only |
| C1 | Random deletion to the same retained count as each rule | Control for fewer rows |
| C2 | Random deletion matching retained counts within source and preference class | Control for changed composition |
| B1 | No deletion, each vote weighted by one over its source's size, so every source carries equal total weight | Source balancing baseline |
| B2 | No deletion, each vote weighted by one over the square root of its source's size, so source totals grow with the square root of size | Tempered balancing. B1 gives a 73 row source the same weight as Oseland's 19,400 rows, which can make training noisy |
| B1t, B2t | B1 and B2 trained on the three classifier training groups only, the same rows as the W2 classifier, chosen between on inner validation | Mechanism comparator for W2 (A10) |
| W1 | No deletion, generalized cross entropy | Robust objective |
| W2 | No deletion, learned per example weights | Deep learning arm |

C1 and C2 use ten repetitions each, with the same outer tests and tuning budget as the rule they match.

**Implementation contract (fixed before code is frozen).**
* **Noninteger sensation.** One mapping for every rule that uses sensation classes (R1, R4, R5, R7, N2). Nearest integer, with exact halves rounded toward neutral (2.5 becomes 2, −0.5 becomes 0). 2,259 primary votes sit exactly on a half. The stage 0 pilot was not consistent here, and its rerun on the final cohort moved some numbers materially (R5's hardest hit source fell from 41.0% to 9.2%).
* **Rules that need extra variables.** R2 applies only to rows with acceptability, and rows without it are kept. R3 and R6 test each variable only where it is recorded, so a missing value never triggers removal. MARM applies only inside Track B.
* **R4 and N2 include complete case deletion.** Both need all five inputs, so they run as R0 followed by the rule, which matches how N2 was published. Their added effect is measured against R0, with C1 and C2 drawn inside the complete case pool. Their H1a contrast against A0 is reported as the sum of the R0 step and the added step.
* **Two kinds of rule.** Input only rules (R0, R3, R6, P7) define a test subset from inputs alone, so it could be known before a vote is asked. Label based rules (R1, R2, R4, R5, R7, N2, MARM) need the vote, so their test subsets are retrospective. The untouched full test source stays primary for both.
* **N2.** Clustering uses the five primary inputs on rows complete for them, with k equal to the number of classes. Among cluster to class assignments with no zero cell, the one keeping the most rows is chosen (A10). The primary version matches clusters to three class preference, and a secondary version matches to seven class sensation as in the paper.
* **Failed folds.** A rule fails in a fold when, on training data only, it removes every vote of a preference class. Failure rates are reported over all 45 outer folds. The primary comparison falls back to A0 in a failed fold, so every rule is summarised over the same sources, and the primary result therefore evaluates applying the rule and otherwise A0, not the rule alone. Results over successful folds only are reported separately and labelled conditional. Failures are never repaired with test labels. A class left with very few votes is not a failure. Its count is logged for every component and reported beside the performance results (A10).

## 7. Models and neural experiments

**Tabular panel.** Class prior, L2 multinomial logistic regression and LightGBM (native missing values), with a fixed, preregistered tuning budget.

**Fixed MLP backbone.** Standardised inputs plus missingness indicators, then 128 and 64 units with GELU and dropout, then three logits. Missing inputs take the median of the rows the model trains on. AdamW. Early stopping and setting selection for every arm use one metric, the source averaged Brier score on unfiltered inner validation sources. Learning rate, weight decay and dropout are tuned on inner sources only.

| Neural experiment | Question |
|---|---|
| MLP with training fitted median imputation and missingness indicators, cross entropy | Reference that keeps incomplete records |
| Same MLP trained after each filter, plus C1 and C2 | Does deletion improve prediction, and why |
| Same MLP with source balancing (B1 and B2) | How much does simply rebalancing sources help |
| Same MLP with generalized cross entropy | Does a robust objective give a better trade off |
| Same MLP with learned weights | Does learned weighting beat source balancing, without deletion |
| Same MLP with source balancing on the three classifier training groups (B1t and B2t) | How much of W2's difference from balancing comes from its use of the weighting group rather than from training on fewer sources |
| Preference only versus preference plus ordinal sensation head | Does auxiliary supervision help |

**Learned weighting.** Meta-Weight-Net adapted as follows. A small network maps each training vote's loss to a weight between 0 and 1, normalised to a mean of one within each mini batch. It is updated to minimise log loss on the unfiltered weighting sources, averaged with equal weight per source so one large source cannot dominate. Sources rotate through classifier training, weighting and validation roles over the five inner folds in section 5. Settings are chosen on the same inner validation Brier score as every other arm. The original method assumes a small clean and balanced meta set, which DB II sources are not, so the weights mean usefulness for that objective, not whether an occupant answered correctly. At a given network state two votes with the same loss get the same raw weight, so the network cannot tell an unmeasured context from noise among votes of equal loss. Its learned mapping can still raise or lower weights with loss through the meta objective, so it is not a fixed downweighting of hard votes. Source balance enters its learning signal through the meta loss, but the classifier objective carries no explicit source weights. The backbone stays fixed across the weighting comparison.

**Multitask.** Same training records and feature handling for both heads at first. Adding partially labelled records is a separate later experiment.

## 8. Endpoints

**Primary result.** For each held out source, Brier score of the raw trained model minus Brier score of the cleaned trained model, both on the same untouched test votes, averaged with equal weight per source.

**Key secondary.** Log loss, and record weighted Brier. Log loss clips the true class probability at 1e-7, which caps one vote at about 16.12 nats, and the share of votes at the clip is reported per arm, since a finite mean log loss does not show adequate class support (A10).

**Other secondary.**
* Macro F1, per class recall and calibration (reliability curves and ECE with stated binning)
* Preference log loss and per class recall among strong sensation votes (mapped sensation ±2 or ±3), among unacceptable votes where acceptability was recorded, and among uncommon sensation and preference combinations
* Decision loss for cooler, hold or warmer recommendations, with a published cost matrix and a range of cost ratios, scored against the stated preference, so a hot vote that asks for no change counts as no change
* Retention by source, preference class, climate, cooling type and building type
* All results also split by missingness group F, P and S

**Evaluation selection effect (diagnostic only).** One fixed model, the A0 trained MLP, scored on the full test source and on its filtered subset. The signed difference can go either way. Input only rules give subsets that could be known before a vote is asked. Label based rules give retrospective subsets, never a deployable filter. Where a rule leaves an empty subset, as R0 does for the 13 S sources, coverage is reported as zero and the effect as undefined, never as zero.

## 9. Uncertainty and inference

* Sources are the units. Show every source's paired effect and leave one source out influence. Intervals come from resampling sources, with a contributor level sensitivity.
* Before opening outer tests, set the smallest meaningful Brier difference from a practical rationale, for example the difference that changes the preferred cooler, hold or warmer recommendation for a meaningful share of votes under the published cost matrix. The noninferiority margins m_B for Brier score and m_L for log loss are set the same way and separately, since the two metrics sit on different scales. Development variability is used only to judge whether these differences can be measured precisely, not to define them.
* If an interval spans both meaningful benefit and meaningful harm, the result is inconclusive. It is not equivalence. A noninferiority test that does not reject is not evidence of inferiority.
* Resampling sources treats them as the units but does not capture the dependence created by overlapping training sets across outer folds. Intervals are described as source level uncertainty for this design, not total uncertainty.

## 10. Gates during development (before opening outer tests)

1. **Provenance.** Finalise the publication, campaign, building and grouping table (section 4). The ACT2 pair and the author overlaps come first. Also check the survey protocol of G01 (Oseland 1998), none of whose 1,027 votes at +3 sensation ask for no change (A10).
2. **Retention.** Run each rule on training folds only. Drop a rule that removes almost nothing, based on retention alone.
3. **Class support.** Record per class counts in every test source and in the training rows of every component. Sparse classes limit class specific conclusions but do not remove a source from the primary Brier analysis.
4. **Runtime.** Benchmark one representative outer fold. Then freeze the tuning budget, which model families get the full control panel, how deletion repetitions and seeds are averaged, and which multitask comparisons stay secondary. With one seed per deletion repetition, the course controls alone are 4 deletion arms (R0 and three rules) × 2 controls × 10 repetitions × 45 outer folds = 3,600 outer fits before tuning, each an ensemble of five inner models, so 144,000 MLP fits with eight settings. The ladder in A8 decides what is cut. Do not cross every filter, loss, head and weighting strategy.
5. **Precision.** Estimate achievable interval width from inner loop runs. If it is far wider than the smallest meaningful difference, reduce the number of rules or arms and record the amendment before opening outer tests. A binary change versus no change target is a different question, since it drops warmer versus cooler errors, so it only enters as a separately justified secondary task.

There is no switch to another direction after seeing results. Once outer tests are opened, the prespecified question is reported whatever the outcome.

## 11. Staging

**Course (11-785, through late November).** Track A primary cohort. A0, R0, one rule from each family (one input rule such as R6, one response rule such as R5 or R1, and N2), C1 and C2, B1 and B2, B1t and B2t, the tabular panel and the neural experiments in section 7, with the primary and key secondary endpoints split by F, P and S. The principal neural comparison is learned weighting against source balancing and the other matched references. A suggested weekly order, to be fitted to the actual course deadlines:
1. Rule implementations under the contract, retention tables and the provenance table
2. Outer and inner split code, tabular panel, C1 and C2, and the one fold runtime benchmark
3. MLP reference and filtered MLPs
4. Generalized cross entropy and learned weighting
5. Multitask comparison, then freeze the code and run outer tests once
6. Analysis and report

**Journal extension.** The full rule list, MARM on Track B, contributor and building level sensitivities, integer only, unknown source and QA fail sensitivities, the full retention atlas, calibration and decision loss. An IterativeImputer sensitivity on the five permitted inputs fitted inside training folds, a sensitivity that treats fewer than 20 training votes in a class as failure if the class support logs call for it, and separately specified comparisons of the rules on a sensation target, none assumed to come out negative (A10). Hue Heat as a conditional replication only after a feasibility check, because its preference scale is 7 point and its rounds are repeated within people and labs.

**Venue.** Building and Environment first. Preregister on OSF before opening outer tests.

## 12. Claims to avoid

* That removed responses are proven wrong. There is no ground truth.
* That a strong sensation vote is a discomfort vote. Many ask for no change.
* That learned weights measure an occupant's reliability.
* First grouped, ordinal, calibrated or transfer comfort model. Direct precedents exist.
* That 45 publication groups are 45 verified independent studies, or that regrouped building keys are physical buildings.
* That the inputs are sensor only.
* That an input absent from the release was never measured.
* That differences between F, P and S sources are caused by missingness.
* That H3 measures the value of source diversity. It compares two whole pipelines.
* That a finite mean log loss shows adequate class support.
* Energy savings or control benefit. Nothing here measures them.
* That a cleaned test score is what an operator would get.

## 13. Constraints

No author contact, no participant data upload, nothing submitted or published on your behalf.

## 14. Implementation appendix (18 October, amended 21 and 22 October and 12 November)

Fixed before any outer test is opened. Items marked candidate need agreement with Prof. Sawyer and are frozen once the runtime benchmark has run. The development pipeline (this repository, see the [README](../README.md) and the [development log](DEV_LOG.md)) implements A2 to A5, A7, A9 and A10 as written, and the scorer for A1 is tested on synthetic predictions only.

**A1. Tests and multiplicity.** Every contrast is a per source Brier difference d_s, averaged with equal weight over held out sources. Its p value comes from a paired sign-flip permutation test. With more than 16 sources it uses 100,000 seeded random sign vectors, where p = (1 + number of flipped means at least as extreme as the observed mean) / 100,001. With 16 sources or fewer, as for H3 on the 16 F sources, every sign vector is enumerated and p is exact. Under the null each d_s is assumed symmetric about zero. Sources are the units and the dependence created by overlapping training sets is ignored, so p values are source level, like the intervals.

| Contrast | Test | Multiplicity | Supported when |
|---|---|---|---|
| H1a, A0 minus rule, four rules | Two sided | Holm across the four rules at familywise 0.05 | Adjusted p below 0.05. A positive mean is benefit and a negative mean is harm |
| H1b, C2 minus rule, four rules | Two sided | Holm across the four rules, as a separate family | Same as H1a |
| H2, balancing minus W2 | Two sided on Brier score, plus one sided noninferiority on strong sensation log loss shifted by m_L | None, because both parts must pass (intersection union test) | Brier p below 0.05 with a positive mean, and the shifted log loss test rejects at 0.05 |
| H2m, three group balancing (B1t or B2t) minus W2 | None, pointwise intervals on Brier score and strong sensation log loss | Outside every family | Descriptive mechanism comparison (A10) |
| H3, R0 minus all rows, F sources | One sided noninferiority shifted by m_B, then one sided superiority | Fixed sequence, so superiority is tested only after noninferiority passes | Noninferiority p below 0.05 |

A noninferiority test flips the signs of d_s + m and asks whether the mean exceeds zero. C1 contrasts, H2m and all exploratory results get pointwise 95% source bootstrap intervals (10,000 resamples, percentile method) and no test. Every interval in the paper is labelled pointwise. An effect that passes its test but is smaller than δ is reported as detectable but below the smallest meaningful difference.

**A2. Seeds and repetitions.** An arm's Brier score for a source is the mean, over the arm's runs, of the Brier score of each run's five model ensemble. Main arms have three seeds. C1 and C2 have ten deletion repetitions with one seed each, or five if the A8 ladder reaches its second rung (repetitions 0 to 4). Probabilities are never averaged across runs, so controls get no extra ensembling.

**A3. Failed components.** The failure rule in section 6 is checked separately in each inner fold, on that fold's training rows. A failed component is replaced by the A0 component from the same inner fold, setting and seed, before settings are chosen, so selection and the outer ensemble both see the replacement. The C1 and C2 components matched to a failed rule component are replaced the same way. Each replacement is logged with its outer fold, inner fold, arm, setting, seed and the class removed. An outer fold counts as failed for a rule when any of its components failed, and failure rates are reported over all 45 outer folds. A sensitivity analysis replaces the whole ensemble with A0 in every failed outer fold, and the conditional analysis keeps only outer folds with no failed component.

**A4. Which rows a rule sees.** A rule and its thresholds are fitted on the rows the arm trains on, before deletion. For ordinary arms these are the training and weighting groups together. W2 is never filtered, and neither are validation groups or the outer test source. Imputation medians and scaling are fitted on the rows each model actually trains on. Missingness indicator weights start at zero, so a model that never saw a missing value predicts from imputed values alone. This prevents an arbitrary response to an unseen indicator value but does nothing about the uncertainty of the imputed value itself.

**A5. Course rules and exact thresholds.** The default course set is R0, R6, R5 and N2.

| Rule | A training row is deleted when | Fitted on |
|---|---|---|
| R0 | Air temperature, humidity, air speed, clothing or activity is missing | Nothing |
| R6 | Any recorded value of air speed, activity, clothing, outdoor temperature (`t_out`) or globe temperature (`tg`) lies more than 3 SD from that variable's mean | Mean and SD over the arm's training rows where the variable is recorded |
| R5 | Mapped sensation is +3, which means recorded sensation above 2.5 | Nothing |
| N2 | After R0, its k means cluster (k = 3 on the five standardised inputs, 10 starts) maps to a different preference class than its own vote, under the cluster to class assignment that keeps the most rows among assignments with no zero cell (A10) | Scaler and clusters on the arm's complete case training rows |

The secondary N2 version uses k = 7 and mapped sensation, as in the paper, with the same matching rule.

**A6. Smallest meaningful difference and margins (candidate).** If one model's probabilities were exactly right, the other model's excess Brier score would equal the mean squared distance between their probability vectors. On that scale δ = 0.010 equals moving about 7 percentage points of probability from one class to another on every vote, and m_B = 0.005 equals about 5 points. m_L = 0.010 nats is the log loss cost of the same 5 point shift when the two classes involved have probabilities between about 0.2 and 0.33. None of these values uses DB II data.

**A7. Tuning budget (candidate).**
* MLP, every arm. Eight settings, from learning rate 0.001 or 0.003, weight decay 0.0001 or 0.01 and dropout 0.1 or 0.3. Batch 512, at most 200 epochs, patience 15 epochs.
* W2 uses the same eight settings with a fixed weighting network (one hidden layer of 100 units), meta learning rate 0.001 and a virtual step of 0.1. W1 uses q = 0.7. Generalized cross entropy (Zhang and Sabuncu 2018), L_q = (1 − p_y^q)/q, is not a proper scoring rule. With true class probabilities η, minimising the expected loss over the simplex gives η_k p_k^(q−1) equal to a constant, so its minimiser is p proportional to η^(1/(1−q)). W1's probability estimate is therefore p^(1−q) renormalised, which equals softmax((1 − q) × logits), for stopping, selection and prediction. Without it, Brier score and log loss would penalise W1 for a sharpening its loss builds in. The inverse is exact only for the population minimiser. With finite data, limited capacity and early stopping it is a principled correction, not a calibration guarantee, so W1 gets reliability curves and ECE like every arm. Disclosure for the preregistration. The distortion was found while testing the pipeline on the smoke split (G23 held out), where W1's mean inner validation Brier score over the 44 development sources was 0.657 with the raw softmax against 0.539 for A0, and 0.540 for W1 after the correction. The correction has no fitted parameter and follows from the derivation above ([development log](DEV_LOG.md)).
* LightGBM. Four settings, from 15 or 63 leaves and at least 20 or 200 rows per leaf, learning rate 0.05, up to 2,000 rounds, with the round count chosen on inner validation Brier score.
* Logistic regression. C of 0.01, 0.1, 1 or 10.

**A8. Runtime decision (ladder amended 21 October).** The benchmark runs one complete outer split, holding out the source of median size, on the machine used for the final run (an RTX 5070 GPU with a multicore CPU). Its time scaled to 45 outer splits is the projected total. The first rung that fits within 48 hours is used. 1, everything as specified. 2, C1 and C2 with five repetitions instead of ten (repetitions 0 to 4), which removes about 35% of the ordinary MLPs and 46% of the tabular components and makes the Monte Carlo noise in each control score √2 times larger. 3, as 2 with no LightGBM controls. 4, as 3 with only inner folds 1 to 3. Cutting control repetitions first keeps the tuning grid, which affects every arm, and the five fold rotation intact. The choice is recorded before any outer test opens.

**A9. Development run.** The development pipeline scores inner validation groups only. It writes outer test predictions to a sealed file with a hash and does not score them. Inner validation results are fold specific and are not used for any global decision, such as dropping a rule. `audit_splits.py` and `r5_crosstab.py` are non predictive. They train no model and open no outer test.

**A10. Amendments after the seventh review round (21 October).** Every change below uses only non predictive information (labels, metadata, rule retention, class counts, runtime) or follows from a derivation, and none was chosen from model performance.

1. **Estimand and wording.**
   * H3 compares complete case training with all row training under the specified missing data handling, evaluated on the 16 fully observed sources. All row training changes sample size, the sources represented, class composition, imputed training inputs and fitted preprocessing together, so H3 does not isolate the value of source diversity. Imputing missing test inputs cannot explain an H3 result, since F sources have none. That issue arises only in the exploratory P and S results (E4).
   * The prespecified imputation is the median of each model's training rows plus missingness indicators whose weights start at zero (A4). An IterativeImputer on the five permitted inputs, fitted inside training folds, is an optional journal sensitivity. The per variable recipe of Nadarajah et al. (2024) is not used, because, as the reviewer reports from its sections 3.2.1 and 3.2.2, its clothing model uses thermal preference and its activity model uses TSVavg as predictors, which our prediction time rule excludes. Its Table 8 R² values (activity 0.13, clothing 0.33, air speed 0.42) measure prediction of the missing variable, not downstream preference performance, so they say nothing about how much a multivariate imputer would help here. LightGBM's native missing value handling is robustness evidence only, since the model changes too.
   * W2 and R5 wording as in sections 6 and 7. A failed noninferiority test is reported as inconclusive, not as inferiority.
2. **Cooling stratification of inner groups.** Each source gets a cooling label from the cooling types recorded on its rows. AC when every recorded row is air conditioned (11 sources), NV when every recorded row is naturally ventilated (13), otherwise mixed (21). Mixed covers sources with two or more types, the four sources of mixed mode buildings only (G18, G31, G36, G40), G29 (mixed mode plus unrecorded rows) and G32 (478 votes, no type recorded). Strata are F, P and S crossed with this label, taken from the stratum with the most sources in the full table to the one with the fewest, in an order that is the same in every outer split. Inside a stratum sources are sorted by size, every full block of five goes one to each group in a seeded random order, and each leftover source goes to the group with the fewest sources, then the fewest of its F, P, S group, then the fewest of its cooling label, then the fewest votes, then a seeded draw. A plain nine cell block design was rejected, because 44 sources in nine cells leave most cells under five, which in simulation widened the P and S imbalance to two sources. Balance is set on source counts, not vote shares, because G01 alone holds 9,038 of the 36,017 NV votes. Over all 45 outer splits (`runs/audit/group_balance_summary.csv`) the old scheme let the count of NV only sources differ by up to 6 between groups (mean 2.9), and the new one by exactly 1 in every split, while groups keep 8 or 9 sources and F, P and S counts still differ by at most 1. The cost is a wider spread of group vote totals (largest over smallest group, maximum 3.57 before and 4.06 after, driven by G01). These balance properties are checked for this cohort, not guaranteed by construction, and the audit is rerun if the grouping changes after the provenance gate.
3. **N2 matching rule.** Tan et al. (2025, Section III-E-2, p. 170314), as transcribed by the reviewer from the PDF, select among all cluster to class combinations "the one without zero-value elements and gives the highest number of datapoints", and add that users may instead keep the most points at the cost of omitting classes. The reviewer reports that Algorithm 2 states only the maximised sum. The earlier A5 maximised kept rows without the zero cell exclusion, so it did not follow the paper's text. The rule now gives zero cells a penalty larger than the total count before the assignment is solved, which picks the largest assignment with no zero cell when one exists and otherwise the one with the fewest zero cells, logged as such. It matched exhaustive search over permutations on 3,000 random tables. A retained class of one vote satisfies this rule, so the single positive left in the paper's Table 8 is consistent with its text, not a contradiction. Under the new rule a class rarely drops to zero, which means near empty classes appear in the class support log rather than as failures. Our own reading notes did not record this sentence, and the reviewer's further reading of Table 5 was not adopted because its numbers could not be checked here. Over all 45 outer splits and five inner folds, every component had an assignment with no zero cell. Rerunning the clustering in every component with both rules, the three class N2 assignment was identical in all 225, and the seven class N2s assignment changed in 1 of 225, where the old rule would have given a sensation class an empty cell. So the change matters for fidelity to the paper and for N2s, and leaves the course N2 unchanged in this cohort.
4. **Class support and clipping logs.** Every trained component logs its preference class counts after deletion (`class_support.csv`, and kept counts in `retention_components.csv`), including every C1 and C2 repetition and the W2 classifier and meta rows. The scorer reports per arm the share of test votes whose true class probability sits at the 1e-7 clip (`logloss_clipping.csv`). The failure definition stays at zero votes. Treating fewer than 20 as failure would evaluate a more protective fallback and hide the damage a rule does, so it is at most a sensitivity (section 11). Over all 45 outer splits and five inner folds (`runs/audit`), no course rule failed in any component, and under R0, R5 and R6 every class kept at least 4,957 training votes. N2 is the exception. Its warmer class kept a median of 3,886 votes but fewer than 500 in 33 of 225 components (minimum 94), so it would never trigger the failure rule while leaving warmer nearly empty in about one fold in seven. That is the pattern the support log exists to show, and these counts are reported beside N2's results.
5. **Mechanism comparator for W2.** W2's classifier trains on three groups and uses the fourth only through its meta objective, while B1 and B2 train on four. B1t and B2t apply the same balancing to the three training groups only, with the choice between them made on inner validation as for H2. H2 is unchanged and stays the practical comparison. H2m (three group balancing minus W2) is reported with pointwise intervals only, outside every test family, and asks how much of W2's difference from balancing comes from its use of the weighting group. Cost is 240 more MLP fits per outer split (2 arms × 3 seeds × 5 folds × 8 settings), 5.6% of the 4,280 before. Multiplying learned weights by balancing weights is a different W2 variant and is not added.
6. **R5 composition.** On the primary cohort (`runs/r5_crosstab`), 2,740 votes map to +3 sensation, of which 93.2% ask for cooler, 4.5% for no change and 2.3% for warmer. R5 removes 9.3% of all cooler votes, 0.29% of no change votes and 0.45% of warmer votes. Among strong sensation votes the 15.8% asking for no change come mostly from −2 votes (30.4% of them) and +2 votes (12.1%). Hu et al. (2019) removed +3 votes because only 31 hot votes came from their own iTCM data, with upper temperatures of 30.6 °C (generic iTCM), 29.9 °C (personal iTCM) and 31.9 °C (their ASHRAE selection), and then removed +3 from both datasets, so the rule's rationale does not carry over to DB II preference prediction. G01 has no no change vote among its 1,027 +3 votes, which is added to the provenance gate. These tables are descriptive label statistics over all 45 sources, like the stage 1 class counts, and contain no model performance.
7. **Runtime ladder.** As in A8.
8. **Tests on 21 October.** See DEV_LOG.

**A11. Amendments after the eighth review round (22 October), pending Prof. Sawyer's sign off.** As in A10, nothing below was chosen from model performance on a confirmatory source.

1. **Development pool.** The eight sources drawn with seed 2026 (3 F, 3 P, 2 S, among them G01) were scored as outer tests on 22 October, so they become the development pool rather than being redrawn, since a fresh draw cannot undo scores already seen. They keep their roles as training, weighting and validation sources in every confirmatory split and only leave the set of outer test sources. The midterm results come from them (`run_dev_pool.py`, `score_dev_pool.py`), and their scores may inform settings before the freeze, which is their purpose. The remaining 37 sources are the confirmatory set. `run_all_splits.py` skips development sources as outer tests and `score_sealed.py` skips them when it opens the sealed predictions once after the freeze, so development and confirmatory results are never pooled. The pool is read from `dev_pool.json`, whose hash is written into the confirmatory output. **Merge rule.** If the provenance gate merges a group with a development source, the merged group is development as a whole, leaving 36 confirmatory sources after one merge and 35 after two. H3 then runs on the 13 confirmatory F sources, where the sign-flip test enumerates all 8,192 sign vectors and the smallest attainable p is 1/8,192. `--dev-pool none` reproduces the fully nested design with 45 outer tests as a sensitivity.
2. **Equivalence for H1a and H1b.** With 37 sources a superiority test alone cannot tell a precise null from an underpowered one. Each rule therefore also gets an equivalence test within ±δ, made of two one sided sign-flip tests (d_s + δ above zero, and δ − d_s above zero), with p_eq the larger of the two. Holm is applied to the four p_eq values separately from the superiority family. Decisions are benefit or harm when the superiority test rejects (with ", below delta" when the mean lies inside ±δ), otherwise "no meaningful difference" when the equivalence test rejects, otherwise inconclusive. In simulation with 37 sources and the true mean on the boundary δ, the equivalence test rejected in 4.7% of 300 runs.
3. **Strong sensation noninferiority.** The noninferiority part of H2 uses sources with at least 30 strong sensation votes, since a source log loss over 4 or 6 votes (G42, G41) is mostly noise. Eight of the 45 sources fall below 30 and two below 10. Two sensitivities are reported beside it, the same test over every source and a vote weighted version with weights proportional to each source's strong sensation count. H2m uses the same rule.
4. **Small source sensitivity.** H1a is repeated over sources with at least 200 votes. Nine sources fall below (G37 to G45).
5. **W2a, an exploratory attention weighter.** W2's weighting network sees only each vote's loss, so two votes with the same loss get the same weight. W2a replaces it with a small attention network trained by the same meta objective. Each vote in a mini batch becomes a token of 14 features (detached cross entropy, one hot preference class, the five standardised inputs and their five missingness flags), projected to 32 dimensions with a ReLU, passed through two head self attention across the mini batch with a residual connection, and mapped to a weight by a sigmoid, then normalised to mean one as in W2. W2a is in the development and smoke presets only, outside every test family, and if it is reported in the paper it carries pointwise intervals and the label exploratory. It adds 40 fits per outer split at one seed, trained in batches of at most 40 models because each holds a batch by batch attention matrix.
6. **Secondary metrics.** Per arm and per source the scorers report accuracy, macro F1 (a class absent from both the truth and the predictions is skipped), top label ECE with 15 equal width bins and the vote weighted Brier score next to the source averaged one, plus the clip shares that A10 item 4 put in `logloss_clipping.csv`, now in `secondary_by_arm.csv`. None of these changes a hypothesis or its decision rule.
7. **Weight diagnostics.** For W2 and W2a every outer split logs the mean learned weight by preference class crossed with strong sensation and by binned training loss, and for W2 the raw weight function on a loss grid. Figures use the setting each run selected on inner validation.
8. **Baseline reproduction.** Haghirad et al. (2024), random forest on thermal preference with twelve inputs, complete case on every DB II v2.1.0 row with a preference vote, 18,532 rows against the paper's 17,814 (v2.1 merges the paper's MV cooling type into mixed mode, so those rows cannot be dropped). Random stratified 70/30 split against the paper's 72.4% accuracy, then the same model with each development source held out in turn. No confirmatory source is ever held out by this script. Luo et al. (2020) is not reproduced, because `t_out_monthly` is too sparse in v2.1 (5,046 complete rows against 10,618).
9. **Midterm preset.** `dev_fast` keeps the A7 grid and stopping rule and uses one seed and three control repetitions. It is for the development pool only and is not an A8 rung.

**A12. Amendments before the code freeze (12 November), pending Prof. Sawyer's sign off.** Nothing below was chosen from model performance on a confirmatory source. Items 1 and 2 follow the development pool results of 23 October, which A11 item 1 allows to inform settings before the freeze.

1. **Weighting comparisons.** W2a moves from the development presets into the protocol preset, with three seeds like the other main arms. A new arm, W2f, is its attention ablation. W2f receives the same 14 vote features (detached loss, one hot preference class, the five standardised inputs and their five missingness flags), projects them to 32 units with a ReLU and maps them to a weight with a sigmoid, normalised to mean one in each mini batch, exactly as W2a does, and starts from the same seed stream, so the shared parameters begin equal. It has no attention layer, so each vote's weight depends on that vote alone. Inputs, meta objective, data roles, settings grid, seeds and stopping rule are the same for W2, W2f and W2a. Network sizes are logged in every split (301 parameters for W2, 513 for W2f, 3,585 for W2a). Four comparisons are reported, BAL minus W2a, W2 minus W2f (what the extra vote features add), W2f minus W2a (what attention across the mini batch adds) and W2 minus W2a, on Brier score and on strong sensation log loss, each with pointwise source bootstrap intervals and no test, outside every hypothesis family and labelled secondary. W2f minus W2a measures attention together with the interaction between votes it allows and its extra parameters, so it is not reported as isolating any single one of them. The two arms add 240 fits per outer split (2 arms × 3 seeds × 5 folds × 8 settings). On the development pool W2 minus W2a was 0.0047 with a pointwise interval of −0.0005 to 0.0101, so W2a is kept as a secondary comparison rather than promoted to a hypothesis.
2. **No Transformer predictor.** A Transformer that predicts thermal preference from the inputs would be a new predictor family, a different role from W2a's attention, which only sets training weights. It is left out of this study for scope and schedule, and named as future work.
3. **Freeze record and integrity checks.** `freeze.py` writes `freeze.json` after the runtime benchmark, and only when git reports a clean, committed working tree. A tree whose state git cannot report counts as not clean. It holds the confirmatory configuration with the chosen A8 rung and its hash, a hash over every pipeline source file with line endings normalised together with the git commit and whether the tree was clean, the data hashes, the development pool and its hash, the list of confirmatory sources, the sealed ensembles every split must hold, and δ, m_B, m_L, the minimum counts and the number of permutations. The file is committed and tagged and its hash is cited in the preregistration. `run_all_splits.py` takes its configuration only from `freeze.json`, stops if the code differs from the frozen code, and stops if its output folder holds a finished split from another configuration or other code. Every split records the configuration, code and data hashes in its sealed file and manifest. `score_sealed.py` first stops if its own code, or any other pipeline file, differs from the frozen code. Before opening any prediction it checks the whole run folder against `freeze.json`, that every confirmatory source has exactly one finished split and no other split is present, that each split's configuration, code and data hashes equal the frozen ones, that each sealed file still matches the hash recorded when it was written, that it holds exactly the expected ensembles as finite probability arrays of the right size, that the balancing choice H2 and H2m read is recorded once for every seed and comparator, and that every logged rule failure was replaced by A0 components for the rule, C1 and C2 and nothing else was. Any problem stops the scorer with a report and nothing scored. A run in progress can be checked without opening any prediction. There is no option to score an incomplete run, because that would open confirmatory outer tests before the run is complete.
4. **Reporting H2.** The margins in A6 stay as they are. Decisions follow the tests in A1. If the strong sensation noninferiority test does not reject, the result is reported as noninferiority not shown, never as inferiority, and H2 is supported only when both of its parts pass. The development projection of a 0.024 half width against m_L = 0.010 is a reason to expect an uncertain result, not a reason to move the margin.
5. **Runtime projection.** `project_runtime.py` now scales the benchmark to the confirmatory splits still to run (37), not to all 45.

## Sources

* [Xiong et al. 2024 (P9), author copy](https://ruoxinx.github.io/assets/pdf/1-s2.0-S0360132323010806-main.pdf)
* [Guo and Aviv 2026 (P18)](https://doi.org/10.1016/j.buildenv.2026.114426)
* [Tan et al. 2025 (N2)](https://doi.org/10.1109/ACCESS.2025.3615311)
* [Hu et al. 2019 (P29)](https://doi.org/10.1145/3360322.3360843)
* [Nadarajah et al. 2024 (P12)](https://doi.org/10.1016/j.jobe.2024.110319)
* [Shu et al. 2019, Meta-Weight-Net](https://proceedings.neurips.cc/paper/8467-meta-weight-net-learning-an-explicit-mapping-for-sample-weighting.pdf)
* [Zhang and Sabuncu 2018, generalized cross entropy](https://arxiv.org/abs/1805.07836)
* [Hue Heat data descriptor (P84)](https://backend.orbit.dtu.dk/ws/portalfiles/portal/414852697/s41597-025-05962-1.pdf)
* [ASHRAE DB II repository](https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II)
