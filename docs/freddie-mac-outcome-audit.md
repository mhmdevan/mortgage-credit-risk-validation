# Review the Freddie Mac outcomes

Generate the audit from the validated performance and outcomes of the same run.

```bat
uv run --locked credit-risk audit-outcomes
```

The audit chooses up to 10 cases per primary label. Selection prioritizes
events in the termination month and cases with an `RA` observation, then
samples across outcome reasons. A fixed hash breaks ties. The command
lists the actual sample size when a label group has fewer than 10 cases.

| File in `reports/local/outcome_audit/` | Use |
| --- | --- |
| `review_template.csv` | Copy to `reviewed.csv` and fill the two review columns. |
| `monthly_paths.csv` | Review the calendar and termination evidence for each case ID. Read delinquency and balance codes as text to preserve leading zeroes. |
| `review_key.csv` | Pipeline decisions for comparison after the independent review. |
| `outcome_sensitivity.csv` | Transition counts for the primary and `RA`-inclusive definitions by cohort and maturity. Rows with cohort `all` give totals by maturity. |
| `manifest.json` | Input hashes, sample counts, output hashes, and the total changes under the alternate definition. |

For each case, use the monthly path to find the earliest accepted numeric
status of `03` or higher from the month after the snapshot through the
horizon end, by the cutoff and effective exit. Mark `0` for complete
event-free follow-up or confirmed voluntary payoff with complete numeric
status through exit. Mark `unknown` when the remaining evidence leaves the
outcome unresolved. For a `1`, enter the event month as `YYYY-MM-01`. A
`missing` or `quarantined` row does not establish an accepted status.

After the reviewer fills the copy, compare the label and event month for
each case ID.

```bat
uv run --locked credit-risk audit-outcomes --reviewed-csv "reports\local\outcome_audit\reviewed.csv"
```

Record the number reviewed and reconcile the reported case IDs with the
reviewer before merging. Keep the case-level audit files local. The
sensitivity summary adds an observed `RA` in the same at-risk window as a
qualifying event and counts any resulting label or earlier event-month
changes. Use the aggregate transition counts for review.
