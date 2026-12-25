# Mortgage Credit Risk Validation

This project studies whether a monthly review queue can prioritize mortgages
with a higher risk of a recorded delinquency of at least 90 days in the
following 12 months.
See the [product brief](docs/problem.md) for the cohort and review policy and the
[experiment protocol](docs/experiment_protocol.md) for the split and model comparison.

## Run the bootstrap demo

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run these commands from the repository root in Windows CMD.

```bat
uv sync --locked
uv run --locked credit-risk demo
```

The demo reads the two synthetic CSVs in `tests/fixtures/` and prints their
record counts as JSON. It exercises the installed CLI and fixture files.

## Run the checks

```bat
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

GNU Make provides the same commands through `make sync`, `make lint`,
`make test`, and `make demo`.

## Synthetic fixture

Both CSVs represent normalized tables. Keep loan identifiers and status codes
as text. Month keys use `YYYY-MM-01` to identify a reporting month. The
historical decision point is the end of that month.

- `origination.csv` contains one row per loan with origination attributes.
- `performance_monthly.csv` contains one row per loan and reporting month.
- The four first-payment months cover the planned Train, Tune, Calibration,
  and OOT windows. Each month includes one history with an observed event
  and one with 12 complete event-free follow-up months.
- `SYN000000001` first reaches status `03` at month 12. `SYN000000009` has
  status `XX` and incomplete follow-up.

## Freddie Mac data source

The [source contract](source.yaml) records the 2018 annual sample of Freddie
Mac's Single-Family Loan-Level Dataset. Its file naming and format reference
is the [October 2026 General User Guide, Release 48](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf).

1. Open the [dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
   select **Access Historical Data**, and sign in to Clarity Data Intelligence.
2. In **SFLLD Data Download**, choose the **2018 sample** and save the ZIP as
   `data/raw/freddie_mac/sample_2018.zip`.
3. Verify that the ZIP contains `sample_orig_2018.txt` and `sample_perf_2018.txt`.
   Record the release and published performance cutoff from the [release notes](https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf),
   the UTC download time, and SHA-256 hashes for the archive and both members.

Until an authenticated download is verified, use the synthetic CSVs above
for local demos and CI. The fixtures use the normalized table layout. The
Freddie Mac text files are headerless and pipe-delimited.

The [Release 48 schema](src/credit_risk/schemas/freddie_mac_standard_48.yaml)
records the 31 origination columns and 35 performance columns in file order.
Use `credit_risk.freddie_mac.read_freddie_mac_file(connection, path, table)`
with an open DuckDB connection, a path to an extracted text file, and table
`origination` or `performance_monthly`. The reader returns a DuckDB relation
with month fields represented as first-of-month dates and identifiers and
status codes represented as strings. Empty fields become NULL. Published
markers such as `9999` and `XX` remain available for data-quality checks.

Keep the archive, extracted files, and loan-level outputs in the ignored
`data/`, `artifacts/`, or `reports/local/` directories. Public research results
use noncommercial aggregates that comply with the [dataset terms](https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf)
and prevent reconstruction of loan records or identification of individuals.

## Ingest the 2018 sample

Place the downloaded ZIP at `data/raw/freddie_mac/sample_2018.zip` and run
from the repository root.

```bat
uv run --locked credit-risk ingest
```

Ingestion checks the two archive members against the Release 48 schema and
verifies that the origination table contains 50,000 rows. It publishes these
files together in `data/processed/` when both tables are ready.

- `origination.parquet` contains the typed origination records.
- `performance_monthly.parquet` contains the typed monthly records.
- `manifest.json` records the archive and member SHA-256 hashes, schema
  version, output hashes, and row counts.

Use `--dataset-release`, `--performance-cutoff`, and `--downloaded-at` when
you have the download's provenance. Missing values are stored as JSON null.
The guide release and schema version are always recorded. The timestamp
must include a time-zone offset, for example `2026-12-14T00:00:00Z`.

A repeat with identical input and metadata verifies the saved Parquet
checksums and reuses the output. Use `--output-dir` to choose a separate
directory for another input or provenance record. Use `--archive` to point
to a sample ZIP in a different location.

## Validate ingested data

Run the quality checks on the tables already in `data/processed/`.

```bat
uv run --locked credit-risk validate-data
```

The command verifies the ingestion manifest, Parquet hashes, schema, and row
counts. It compares all typed columns to keep one copy of each identical row.
The origination key is `loan_id`. The performance key is
`(loan_id, reporting_month)`. All distinct rows for a conflicting key go to
quarantine.

Each quarantined row has a primary reason. The checks cover blank identifiers,
conflicting keys, invalid month dates, undocumented delinquency or zero-balance
codes, and performance rows whose loan has no accepted origination record.
Freddie Mac's `XX` delinquency marker and blank optional values are preserved.

The command publishes two accepted tables and two `quarantine/` tables under
`data/validated/`. Its manifest links them to the ingestion run and accounts
for every input row as accepted, quarantined, or an exact duplicate removed.
It prints the counts and quarantine reasons to the terminal. Use `--input-dir`
or `--output-dir` to select other run directories.

## Report data quality

Use the completed ingestion and validation outputs to generate the report.

```bat
uv run --locked credit-risk report-data-quality
```

The command publishes `data_quality.json` and `data_quality.csv` together
under `reports/local/data_quality/`. Both contain counts for each source file
and month, including exact duplicates removed and quarantine reasons. The
origination partitions use the first payment month and the performance
partitions use the reporting month. The empty month bucket accounts for
records with a missing or invalid partition month.

Profiles of the accepted rows record distinct loans, date coverage,
missingness, and selected code distributions. Missingness counts SQL nulls
and the schema's documented missing-value codes separately. The combined
rate uses accepted rows as the denominator.

The JSON report records the input and validation manifest hashes. The CSV
uses one row per metric, with file and month scopes for filtering. Use
`--input-dir`, `--validated-dir`, or `--output-dir` to select other run paths.

## Build decision snapshots

Build the cohort from the existing `data/validated/` bundle.

```bat
uv run --locked credit-risk build-snapshots
```

For each accepted origination, consider the first observed reporting month
from the first scheduled payment month through two calendar months later,
inclusive. A verified first report qualifies when the loan is active and
has status `00` (current or less than 30 days delinquent). The observation
month of an identifiable quarantined report takes its place in the same
ordering. [Freddie Mac User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

An accepted zero-balance code or effective month is evidence of termination.
Eligibility uses that evidence once the reporting month and effective month
are both at or before the candidate. A missing effective month defaults to the
reporting month. Each month key is stored as the first day of that month.
`as_of_month` represents the decision at the end of the selected month.

The command saves the following files together in `data/snapshots/`.

| File | Contents |
| --- | --- |
| `snapshots.parquet` | One row per eligible loan with `loan_id`, `as_of_month`, and `first_payment_month`. |
| `eligibility.parquet` | One row per accepted origination with `candidate_month`, `candidate_status`, any termination known by that month, and the primary `exclusion_reason`. |
| `manifest.json` | Validation manifest hash, versioned eligibility rules, output hashes, and counts by decision and exclusion reason. |

The first applicable reason wins in the order `no_report_in_window`,
`quarantined_first_report`, `terminated_by_snapshot`, `unknown_delinquency`
(blank or `XX`), and `not_current`.
Eligible rows have a null reason. Repeating a run verifies and reuses the saved
bundle. Use `--input-dir` or `--output-dir` for a different bundle.

## Build 12-month outcomes

Use the completed `data/validated/` and `data/snapshots/` bundles from the
same run.

```bat
uv run --locked credit-risk build-outcomes
```

For each snapshot month `t0`, the outcome window starts at `t0+1` and ends at
`t0+12`, inclusive. The cutoff defaults to the latest accepted reporting
month across the validation bundle. Supply `--performance-cutoff YYYY-MM-DD`
for a known cutoff or an earlier analysis month. `horizon_mature` records
whether the full calendar window has elapsed by that cutoff, independently
of whether an individual loan has a known outcome.

| Label | Rule |
| --- | --- |
| `1` | An accepted numeric status of `03` or higher is recorded inside the window and by termination. An observed event remains positive when another follow-up month is missing or unreadable. |
| `0` | Twelve months have accepted numeric status and no event, or a voluntary payoff (`01`) is confirmed with accepted numeric status in every calendar month through the effective exit month. |
| `NULL` | Follow-up leaves the outcome unknown. The primary reason identifies a gap, unreadable status, unresolved exit, REO status, or an immature horizon. |

An exit enters the calculation once both its reporting and effective months
are at or before the earlier of the horizon end and performance cutoff. The
earliest effective exit ends follow-up, with the reporting month used when the
effective month is blank.
Conflicting codes for that exit leave its reason unconfirmed. The output
flags events recorded in the effective termination month and records the first
`RA` month independently. [Freddie Mac User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

The command publishes `outcomes.parquet` and `manifest.json` under
`data/outcomes/`. The Parquet contains one row per eligible snapshot with
its `label`, `outcome_reason`, `event_month`, and follow-up counts.
`at_risk_months` spans the observable calendar months through the horizon or
an earlier termination. `followup_months` counts accepted reports in that
span and `known_status_months` counts reports with numeric status. Month
keys use the first day of the month. The manifest includes both input hashes,
the cutoff source, outcome counts and monthly coverage. The same inputs and
cutoff reuse the verified bundle. Use `--input-dir`, `--snapshots-dir`, or
`--output-dir` to select other run directories.

## Build temporal splits

Run after building the snapshot and outcome bundles.

```bat
uv run --locked credit-risk split
```

The command uses the performance cutoff from the verified outcome manifest.
For synthetic inputs, supply the cutoff explicitly.

```bat
uv run --locked credit-risk split --snapshots tests/fixtures/split_snapshots.csv --outcomes tests/fixtures/split_outcomes.csv --performance-cutoff 2025-12 --output-dir data/synthetic_splits
```

Input month keys use `YYYY-MM-01`, and the CLI assigns loans by the inclusive
snapshot windows in [the protocol YAML](config/experiment_protocol.yaml).
Every snapshot must have exactly one corresponding outcome. Snapshots outside
the configured windows count toward exclusions. The calendar outcome horizon
determines maturity even when an early event or payoff already gives a label.
The assumed reporting lag determines when the prior split's labels would
have been available before the next window begins.

| Output | Contents |
| --- | --- |
| `splits.parquet` | Loan and month keys, split role, outcome end, label availability and maturity. |
| `development.parquet` | Known outcomes in mature Train, Tune and Calibration cohorts. |
| `cohort_coverage.csv` | Assigned and mature counts by cohort, with known and unknown counts for development cohorts. |
| `manifest.json` | Protocol version, windows, cutoff, input and output checksums and a stable assignment SHA-256. |

Training code can use `credit_risk.temporal_split.read_development_split`
to load one development role. It rejects requests for OOT. Use a fresh
output directory for each split build. The assignment bundle is published
only when all its files have been written.

## Build point-in-time model inputs

Run after building the temporal split bundle.

```bat
uv run --locked credit-risk build-features --split train --output-dir data/features/train
```

With a separate pilot run, point `--validated-dir`, `--snapshots-dir` and
`--split-dir` at that run's bundles. Choose a new output directory for each
build. See the [feature contract](docs/feature_allowlist.md) for the versioned
allowlist, availability assumptions and predictor and target file layout.

## Summarize development cohorts

Build the report from an existing temporal split and its development feature
bundle. The default paths use `data/splits/` and `data/features/train/`.

```bat
uv run --locked credit-risk report-development
```

The report verifies the split and feature lineage against the experiment
protocol. It summarizes Train, Tune and Calibration using the development
label table. It reports immature and unknown outcomes separately. Positive
prevalence uses mature known outcomes as the denominator. The monthly review
budget applies the protocol's fraction with floor rounding before summing
across months. A split can have observations and zero positive events.

The command writes aggregate files to `reports/local/development/` by default.

| File | Contents |
| --- | --- |
| `monthly_development.csv` | Assigned and mature counts, label coverage, positives, negatives and available review slots by snapshot month. |
| `feature_summary.csv` | Missingness, distinct counts and numeric quantiles for one development feature bundle. |
| `categorical_counts.csv` | Observed category frequencies among non-missing values. |
| `manifest.json` | Input hashes, split totals, feature scope and output checksums. |

Use `--split-dir`, `--features-dir`, `--protocol` and `--output-dir` to select
the corresponding paths for another run. Choose a new report output directory.

## Fit the logistic reference

Use the combined development input bundle under `data/p3_development/`.

```bat
uv run --locked credit-risk fit-logistic
```

Train determines the constant prevalence, preprocessing and L2 logistic
weights. Tune selects `C` with monthly Recall@5%, Average Precision, Brier
score and grid order, in that order. Calibration fits a sigmoid to the
selected model's frozen margins. The calibration diagnostics describe the
same rows used to fit that sigmoid.

The command saves the fitted preprocessing and classifier, sigmoid
calibrator, metrics, and input and output checksums to
`artifacts/logistic_baseline/`. Use `--input-dir`, `--protocol` and
`--output-dir` for explicitly named development runs.

## Fit the CatBoost challenger

Use the same verified development bundle to record both models under the
current dependency lock.

```bat
uv run --locked credit-risk fit-logistic --output-dir artifacts/logistic_reference
uv run --locked credit-risk fit-catboost
```

CatBoost uses the allowlisted categorical features directly and represents
missing categories with a fixed token. It fits the CPU grid on Train and
selects one configuration on Tune using the logistic reference's monthly
review and metric code. Calibration fits a sigmoid to the selected
model's raw margins.

`artifacts/catboost_challenger/` contains the selected model in CatBoost's
native format, the sigmoid calibrator, the complete Tune grid results and
the run manifest.

On a CUDA-enabled NVIDIA system, run a small CatBoost GPU fit followed by
the development grid on the same verified inputs.

```bat
uv run --locked credit-risk check-catboost-gpu
uv run --locked credit-risk fit-catboost --device gpu --output-dir artifacts/catboost_challenger_gpu
```

Both commands accept `--gpu-device` and use visible device `0` by default.
The GPU run records the protocol device, effective training device and
selected model settings in its artifacts. `grid_seconds` includes the
candidate fits and their Tune scoring. The OOT freeze records the model
and training device selected for evaluation.

## Record the pre-OOT freeze

Commit the experiment code and configuration, then verify the existing
development models.

```bat
uv run --locked credit-risk freeze-experiment
```

`artifacts/experiment_freeze/manifest.json` records the commit, model and
calibrator checksums, development input lineage, label rules, split
assignments, allowlist, environment lock and seed. The pre-OOT amendment
records GPU training for CatBoost and binds to the versioned protocol.
Dataset release metadata uses the values recorded at ingestion, including
any missing release IDs.

Use the model freeze when preparing and reviewing OOT. The `freeze-oot`
command records the committed evaluation code and prepared cohort in a
separate manifest.

## Prepare the 2024 OOT cohort

Save `sample_2023.zip` and `sample_2024.zip` from the Freddie Mac Standard
Dataset annual samples in `data/raw/freddie_mac/`. Keep the development runs
and their split manifests available at the paths recorded in the freeze.

```bat
uv run --locked credit-risk prepare-oot
```

Eligible January–December 2024 snapshots from the new samples and the frozen
development vintages are included. Preparation verifies coverage for each
calendar month, the source reporting cutoffs for the 12-month horizon, and
loan-ID disjointness with all development assignments. It writes
`data/oot_2024/cohort.parquet` and `predictors.parquet` in the same row order
along with a manifest that records source runs and file checksums. The
predictors contain only the frozen origination allowlist. Construct OOT labels
and score the frozen models during the locked evaluation.

## Evaluate the locked OOT cohort

Commit the evaluation code, then generate the record for Kamran and Mohammad
to review under the experiment protocol.

```bat
uv run --locked credit-risk freeze-oot
```

`artifacts/oot_2024_review/manifest.json` binds the evaluation commit,
prepared cohort and feature checksums, source provenance and cutoffs, frozen
model and calibrator checksums, and the evaluation settings. If any inputs or
the evaluation commit change before review, use a new `--output-dir` for the
updated record. Resolve any blocking validation findings in the review.

After the review, run the locked evaluation using that exact record.

```bat
uv run --locked credit-risk evaluate-oot --reviewed artifacts/oot_2024_review/manifest.json
```

`reports/local/oot_2024/metrics.json` contains the primary known-outcome
comparison, paired within-month bootstrap intervals, monthly outcome coverage,
and the three sensitivity checks. Stability diagnostics show results for LTV
bands at 80% and 90% (plus missing LTV) and zero, one, or at least two missing
features. Slice recall uses the selections from the full monthly queue. The
reliability diagram compares raw and calibrated predictions in ten equal-width
probability bins. Keep `predictions.parquet` and the run manifest with the
other private outputs to preserve the first evaluation.
