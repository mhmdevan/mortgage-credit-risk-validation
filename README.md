# Mortgage Credit Risk Validation

This project studies whether a monthly review queue can prioritize mortgages
with a higher risk of a recorded delinquency of at least 90 days in the
following 12 months.
See the [product brief](problem.md) for the cohort and review policy.

## Run the bootstrap demo

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run these commands from the repository root in Windows CMD.

```bat
uv sync --locked
uv run --locked credit-risk demo
```

The demo reads the two synthetic CSVs in `tests/fixtures/` and prints their
record counts as JSON. It exercises the installed CLI and fixture files.
The data ingestion, labeling, and modeling commands are future milestones.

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

Keep real input files in `data/`, model artifacts in `artifacts/`, and
private run reports in `reports/local/`. These paths are ignored by Git.
