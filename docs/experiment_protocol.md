# Experiment Protocol — Mortgage Delinquency Review Prioritization

**Task** — P0.3

**Owner** — Kamran. **Reviewer and OOT runner** — Mohammad.

**Protocol version** — 1.0.0, pre-run.

[Product brief](problem.md) · [Versioned experiment configuration](../config/experiment_protocol.yaml)

This protocol specifies how to compare models before evaluating them on the out-of-time (OOT) cohort. The YAML records the settings the implementation should consume. The product brief owns the eligibility and outcome definitions.

## 1. Question and comparison

At a fixed monthly review capacity of **5%**, does **CatBoost** identify more loans with a recorded 90+ day delinquency over the next 12 months than **Logistic Regression**, while preserving usable probability calibration?

| Version | Role | Data used to fit |
|---|---|---|
| Train prevalence | Constant-probability diagnostic baseline | Train event rate |
| L2 Logistic Regression | Reference model | Train |
| CatBoost on CPU | Challenger | Train |

Train and compare both fitted models on the same eligible rows, target and point-in-time feature allowlist. Models may use their own preprocessing. Fit preprocessing on Train and apply it unchanged to later splits. The YAML sets a small grid for each model and seed `42`. Choose the setting on **Tune** by Recall@5%, followed by Average Precision, lower Brier score and finally grid order. Use raw scores and probabilities for tuning. Keep the chosen Train-fitted weights for calibration and OOT.

Fit a separate **sigmoid calibrator** for each chosen model on its Calibration rows, using its frozen raw margin for the positive class. On OOT, report raw and calibrated probabilities for diagnostics. Use each model's **calibrated probability** for the primary comparison and promotion decision. The constant baseline supplies a reference for Brier score and prevalence. [Calibration on data disjoint from model fitting](https://scikit-learn.org/stable/modules/calibration.html)

## 2. Temporal splits

Split by the **snapshot month**, with inclusive bounds. Origination year identifies a data file and may differ from the snapshot year.

| Split | Snapshot months | Allowed use |
|---|---|---|
| **Train** | 2016-01 through 2018-11 | Fit preprocessing, baseline and candidate models. |
| **Tune** | 2020-01 through 2020-11 | Select configurations and record development diagnostics. |
| **Calibration** | 2022-01 through 2022-11 | Fit the sigmoid mappings with model weights fixed. |
| **OOT** | 2024-01 through 2024-12 | Evaluate the frozen models, metrics and review policy. |

The outcome window is `t0+1` through `t0+12`. A cohort is mature when its outcome window ends on or before the documented performance cutoff. For split sequencing, assume the completed outcome is available one month later, at `t0+13`. The latest allowed outcome availability of each development split must precede the first snapshot month of the next split. For example, a November 2022 snapshot requires outcome coverage through November 2023 and has assumed label availability by December 2023, before OOT begins in January 2024.

Use one eligible snapshot per loan and require zero loan-ID overlap across splits. Exclude months outside the configured windows from assignment. Use only mature cohorts with known outcomes for supervised development. OOT stays outside development, and its outcomes are opened for the locked evaluation. Before that evaluation, verify full outcome coverage through the final configured OOT month. Record the count and share of unknown outcomes by month, and use **identical scored rows** for both fitted models.

## 3. Metrics and uncertainty

| Role | Metric or check | Rule |
|---|---|---|
| **Primary** | Recall@5% | Within each snapshot month, select the highest-scored `floor(0.05 × n)` eligible evaluation rows. Use a fixed ascending SHA-256 tie-break over the UTF-8 loan ID and then the original ID if hashes match. Pool selected positives and all positives across months before dividing. |
| **Calibration guardrail** | Brier score | Compute the mean squared error of the positive-class probabilities. CatBoost's calibrated Brier must be at most **1.02 ×** Logistic Regression's calibrated Brier on the same OOT rows. |
| **Validity guardrails** | Data, outcomes and scoring | Zero duplicate keys, cross-split loan overlap, future-feature violations and invalid or unpaired predictions. OOT cohorts must be mature. Resolve blocking validation findings before promotion. |
| **Diagnostics** | Average Precision, Precision@5%, calibration, coverage and stability | Report AP with prevalence, precision with review count, and raw versus calibrated Brier with a reliability diagram. Report outcome coverage and monthly Recall. Inspect LTV and missingness slices, marking slices with fewer than 30 positives as limited evidence. |

If a month has zero positives, it contributes zero to the pooled recall numerator and denominator. An evaluation set with zero positives has undefined recall. A month with fewer than 20 evaluation loans has zero review slots under the hard cap. Precision is undefined when the review count is zero. [Average Precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Brier score definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

Calculate a **paired 95% percentile bootstrap interval** for `Recall@5%_CatBoost − Recall@5%_Logistic`. Resample loans with replacement within each snapshot month and keep both model scores and the outcome together. For each of **2,000 replicates**, recalculate the monthly ranking and capacity for each model, then the pooled delta. Use seed `42`. Report AP intervals from the same resamples. Drop undefined replicates and report the count. If fewer than **1,900** delta replicates are usable, treat the interval as insufficient for promotion. This interval is conditional on the observed months. Report the month-level results to show sensitivity to cohort variation.

## 4. Promotion rule

Compute the effect in **absolute recall units**. A move from 25% to 28% is a gain of **0.03**, or three percentage points.

| Decision | Condition |
|---|---|
| `promote_catboost` | OOT is valid, all guardrails pass, the point gain is **at least 0.03**, and the **lower** bound of the paired 95% interval is **strictly above zero**. |
| `retain_logistic` | The experiment and reference are valid, and the challenger misses the point gain or the Brier guardrail. |
| `insufficient_evidence` | Required evaluation is invalid or undefined, a blocking finding remains, or the point and Brier conditions pass but the interval is insufficient or its lower bound is at or below zero. |

Use the status and values from the locked primary evaluation in the decision record. Sensitivity results inform the limitations of that decision.

## 5. Sensitivity analyses

Reuse the OOT predictions from the frozen models. Keep the models, calibration and scoring code fixed across scenarios. Reapply the same 5% policy to each scenario's population and report the row count, coverage, positive count, selected count, unknown outcomes among selected loans and any change in model comparison.

| Scenario | Check |
|---|---|
| **Include documented REO (`RA`)** | Recognize a recorded REO event inside the horizon and on or before the reported termination month as positive. Compare with the primary numeric delinquency definition. |
| **Exclude early payoff negatives** | Remove negatives assigned from confirmed voluntary payoff before the end of follow-up. Keep observed positives and negatives with complete 12-month follow-up. Check how the comparison changes. |
| **Rank all eligible loans in matured cohorts** | Include unknown outcomes in the ranking and monthly review budget. Report known-outcome coverage among selected loans, the recall among known positives, and precision bounds that treat selected unknowns as all negative or all positive. |

An alternative scenario that changes the training target requires its own development run and versioned protocol. [Freddie Mac source definitions](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

## 6. Freeze and handoff

Before evaluating OOT, Kamran and Mohammad review the **code commit, protocol version and hash, data release and checksums, label definition version, temporal split manifest, feature allowlist, environment lock, seeds, and model and calibrator hashes**. Mohammad runs the first locked OOT evaluation and preserves it with the decision report.

If the team changes the label, split, model, scoring policy or promotion rule after viewing OOT model performance, record a new protocol version and reserve a fresh holdout for the revised claim. Record the concrete experiment freeze once the data and artifacts exist.
