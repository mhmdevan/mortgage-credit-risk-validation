# 2024 out-of-time validation decision

**Decision `retain_logistic`.** Keep the frozen Logistic Regression model for
the 5% monthly review policy. It captured 80 of 325 observed delinquency events
within 2,471 review slots. Under the same policy, CatBoost captured 68.

## Population and models

The Freddie Mac cohort contains 49,720 mature snapshots dated January through
December 2024. The primary comparison uses 49,543 snapshots with known outcomes
(99.64% coverage). There were 325 positives (0.656% prevalence) and 177 unknown
outcomes. The target is a recorded 90+ day delinquency in the 12 months after
the snapshot. Each month receives `floor(0.05 × known outcomes)` review slots.
[Experiment protocol](experiment_protocol.md)

The reference is the frozen L2 Logistic Regression model with `C=1.0`. The
challenger is the frozen GPU-trained CatBoost model with depth 4, learning rate
0.03, and 300 trees. Both use the same 11 origination features and their saved
sigmoid calibrators. The diagnostic baseline assigns every loan the Train
event rate.

## Locked results

| Model | Events captured | Recall@5% | Precision@5% | Average precision | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 80 | 24.62% | 3.24% | 2.519% | 0.006603 |
| CatBoost | 68 | 20.92% | 2.75% | 3.152% | 0.006460 |
| Train prevalence | 13 | 4.00% | 0.53% | 0.656% | 0.006533 |

| CatBoost promotion criterion | Observed result | Met |
| --- | --- | --- |
| Absolute Recall@5% gain of at least 3.00 percentage points | −3.69 percentage points | No |
| Calibrated Brier at most 1.02 times the reference | 0.006460 versus a limit of 0.006735 | Yes |
| Paired 95% recall-difference interval with a strictly positive lower bound | −9.15 to +1.00 percentage points | No |

The paired interval used all 2,000 within-month bootstrap replicates. It
includes zero and describes uncertainty conditional on the observed months.
CatBoost passed the Brier guardrail and had higher average precision. The
fixed-budget recall gate determines the `retain_logistic` decision.

## Sensitivity and coverage

| Scenario | Review slots per model | Logistic events captured | CatBoost events captured | CatBoost recall difference |
| --- | ---: | ---: | ---: | ---: |
| Include documented REO (`RA`) events | 2,471 | 80 | 68 | −3.69 pp |
| Exclude early voluntary payoff negatives | 2,267 | 79 | 67 | −3.69 pp |
| Rank all eligible snapshots, including unknown outcomes | 2,483 | 80 | 68 | −3.69 pp |

In the last scenario, Logistic selected 17 unknown outcomes and CatBoost
selected 18. The run reported zero cross-split loan overlap, duplicate
analysis keys, future-feature violations, and invalid or unpaired predictions.

## Run evidence

Evaluation code commit `796886d8636bb6476282a8176e6c9eafde679f62` used protocol
`1.0.0` and amendment `1`. All 55 project tests passed on Windows before the
run. The first locked result is preserved in the local run directory, and the
evaluation command binds that result to the reviewed code revision.

| File in the project workspace | SHA-256 |
| --- | --- |
| `artifacts/experiment_freeze/manifest.json` | `fee9d78ec01ddb474faa80af27cde61dd59b6c1220e7e054329635d53a225a29` |
| `data/oot_2024/manifest.json` | `e9ebd4b8c8052fb0e1745fcc0145b166ccf477148586ebf5f50b3d36ca970fa0` |
| `artifacts/oot_2024_review/manifest.json` | `1635baabe6e16b830eaf766161966711bc9463f4bb29e0dd09e7209ccb6d999d` |
| `reports/local/oot_2024/manifest.json` | `75b6e3dab430e9c62595084e1780ae53d5182dce6cfe890142641a5e62e97635` |
| `reports/local/oot_2024/metrics.json` | `539d52766a762f83e4c9973bd3b8295f8b1d20a3678fa94c483ecc388b95f8be` |

The review record captures guide release 48 and individual archive and member
checksums for the 2022, 2023, and 2024 vintages that contributed snapshots.
Their dataset release IDs are blank in the record. Each contributing vintage
had performance data through June 2026, past the December 2025 maturity
cutoff required by the cohort. Monthly metrics, slice diagnostics, and the
reliability plot are preserved with the local run.
