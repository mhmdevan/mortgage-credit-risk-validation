# Monthly review workflow

This example uses the prepared Freddie Mac out-of-time cohort and the frozen
Logistic Regression model selected in the 2024 validation run.
[2024 validation decision](oot_2024_decision.md)

## Run a month

From the repository root, use the locked environment with the prepared bundle
in `data/oot_2024` and the model freeze in
`artifacts/experiment_freeze/manifest.json`. Keep the model and calibrator
artifacts at the paths recorded in that freeze.

```bat
uv run --locked python -m credit_risk.monthly_batch --month 2024-12
```

The batch scores eligible snapshots and exports the selected ranks under the
5% monthly review budget. The December 2024 cohort has 5,001 scored rows and
250 review slots. The command prints the counts, model version, and paths to
both outputs and their manifests.

| Output | December 2024 path |
| --- | --- |
| Ranked scores for the full cohort | `reports/local/monthly_review/2024-12/monthly_scores.parquet` |
| Score manifest | `reports/local/monthly_review/2024-12/manifest.json` |
| Selected loans in rank order | `reports/local/review_queue/2024-12/review_queue.csv` |
| Export manifest | `reports/local/review_queue/2024-12/manifest.json` |

Open the CSV to review the selected loan IDs, rank, calibrated 12-month event
probability, and model version. Keep the loan-level files in the local output
directory. The export manifest records the checksum of its source score file
and scoring manifest.

## Rerun or replay

Run the same command to verify and reuse successful outputs. If the score file
was published before an export error, fix the export issue and rerun the
command to reuse the verified scores. Use `--scored-root` and `--queue-root`
for a separate pair of output locations.

Run the replay command for the aggregate report across all prepared months.

```bat
uv run --locked python -m credit_risk.monthly_replay
```

The 2024 replay summary is saved to
`reports/local/monthly_review/replay/monthly_summary.csv`.
