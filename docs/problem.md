# Product Brief — Mortgage Delinquency Review Prioritization

**Owner** — Kamran  
**Project** — `mortgage-credit-risk-validation`  
**Scope** — v1 retrospective portfolio experiment, P0.1

## Decision and user

A hypothetical mortgage servicing risk analyst has a limited number of loans they can review each month. The analyst receives a ranked queue of eligible early-life mortgages and uses it to prioritize manual case review. The planning capacity is **5% of eligible loans in each monthly batch**. For a batch of `n` loans, the review budget is `floor(0.05 × n)`. A batch of 250 loans yields 12 review slots.

## Working hypothesis

Given information available at the snapshot date, a model can concentrate subsequent serious delinquencies in the monthly review queue. A regularized logistic regression is the reference model. The candidate hypothesis is that CatBoost identifies more observed 90+ day delinquencies at the same review capacity on later cohorts while keeping probability calibration within the agreed tolerance.

## Data selection

Use the **annual sample of the Freddie Mac Single-Family Loan-Level Dataset**. Each full origination vintage has a sample of 50,000 loans, with origination attributes and a companion file of monthly performance. Use the loan sequence number to link these files. The origination fields supply candidate predictors, and the monthly history supplies decision snapshots and subsequent outcomes. [Dataset overview](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [File layout and sample definition](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

Start with **the 2018 origination sample** for the data and label pilot. The documented archive naming pattern gives `sample_2018.zip`, with `sample_orig_2018.txt` and `sample_perf_2018.txt`. Origination vintage identifies the input file. The decision month determines the modeling cohort. Add neighboring origination vintages when their loans can contribute snapshots to a planned cohort. Access is through the Freddie Mac Clarity portal. [Access and download instructions](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)

## Target population and unit of analysis

- **Population** — Freddie Mac sample loans with a first observed monthly record from the month of the first scheduled payment through the following two calendar months, inclusive. Use the earliest report in that window and require documented status `00`, no recorded termination by that month and the required identifiers and dates. A loan whose earliest report fails these conditions does not enter the v1 cohort through a later report.
- **Unit of analysis** — one loan and one eligible snapshot. The modeled row is keyed by `(loan_id, as_of_month)`. Each loan enters at most one monthly review batch.
- **Decision time** — the end of the eligible snapshot month, denoted `t0`. Use features available by that cutoff. Treat the month-end snapshot as the historical decision point and document the assumed reporting lag in the evaluation protocol. Freddie Mac's monthly performance history begins at acquisition, so this is a population of early **observed** loans in the dataset. [Freddie Mac User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

## Prediction horizon and outcome

The event is the **first recorded delinquency of at least 90 days past due** in reporting months `t0+1` through `t0+12`, inclusive. The positive outcome is a documented numeric delinquency status `03` or higher within this window and on or before the reported termination month. A recorded event in the termination month counts as a positive. Flag these same-month cases because the monthly data do not establish daily ordering. [Delinquency status and termination fields](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

| Outcome | Interpretation |
|---|---|
| `1` | A qualifying event is observed within the horizon. |
| `0` | The at-risk follow-up is fully observed and event-free through month 12, or through confirmed voluntary payoff with sufficient observation to establish an event-free exit. |
| `unknown` | The outcome remains unresolved because coverage is incomplete, a reporting status is unreadable, exit is unconfirmed or the horizon is immature. A qualifying event already observed keeps its positive label. |

For a snapshot dated **2018-11-30**, the outcome window is **December 2018 through November 2019**. A first qualifying event in November 2019 is inside the window. An event first recorded in December 2019 is outside it.

## Product output and success

The monthly batch returns `loan_id`, `as_of_month`, the estimated 12-month event probability, review rank and model version. The analyst reviews the highest-ranked loans within the budget. The main comparison is **Recall@5%** on later, fully matured cohorts with known outcomes and identical evaluation populations for both models. Report label coverage alongside the result. A secondary sensitivity analysis ranks the full eligible population and reports outcome coverage among selected loans. **Brier score and calibration plots** assess the quality of the reported probabilities. The evaluation protocol owns the numeric promotion gates, temporal split dates and uncertainty method.

The scope of the findings is the observed Freddie Mac cohort and the recorded event. The retrospective experiment measures prioritization quality. The real-world effect of manual review would require a separate outcome study.
