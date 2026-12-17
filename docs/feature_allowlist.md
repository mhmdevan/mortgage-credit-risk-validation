# P3.2 point-in-time feature contract

The [versioned allowlist](../src/credit_risk/schemas/freddie_mac_origination_features_v1.yaml)
defines the predictors for both model candidates, in output order. The
initial review used the 2018 Train population with mature, known outcomes.
Feature inclusion was based on availability, meaning, and data coverage.
The same list applies to Tune and Calibration.

All predictors come from the Freddie Mac origination file. The retrospective
experiment assumes that the origination and delivery attributes below
were available by the first eligible performance snapshot. The build checks
the verified snapshot key and first scheduled payment month for every row.
Public historical files provide a reconstructed view and omit field-level
publication timestamps. Values and timing follow the
[Freddie Mac Release 48 General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
and the [packaged file schema](../src/credit_risk/schemas/freddie_mac_standard_48.yaml).

## Approved predictors

| Column | Domain | Availability | Reason for inclusion |
| --- | --- | --- | --- |
| `credit_score` | Classic FICO, 300–850 | Underwriting | Borrower credit profile |
| `original_dti` | Debt to income, 0–65% | Underwriting income and payment at delivery | Payment burden relative to income |
| `original_ltv` | Loan to value, percentage with vintage-specific bounds | Original or qualifying delivery valuation | Collateral leverage |
| `original_upb` | Original balance, USD rounded to the nearest thousand | Original note | Loan amount |
| `original_interest_rate` | Note rate, percent | Original note | Contractual borrowing cost |
| `original_loan_term` | Scheduled term, months | Original loan schedule | Repayment term |
| `mortgage_insurance_pct` | Coverage, 0–55%, where 0 means no insurance | Origination coverage in force at purchase | Insurance coverage |
| `number_of_units` | 1–4 units | Origination | Collateral composition |
| `occupancy_status` | Primary residence, investment, or second home | Origination | Declared occupancy |
| `property_type` | Cooperative, condo, planned unit development, single-family, or manufactured housing | Origination collateral record | Property classification |
| `loan_purpose` | Purchase, cash-out refinance, no-cash-out refinance, or refinance unspecified | Origination | Financing purpose |

The build uses the missing-value codes from the source schema and converts
them to SQL null. The numeric predictors use `DOUBLE` and the categorical
predictors use `VARCHAR`. Fitted imputation and category encoding belong to
the training pipeline.

## Excluded fields

| Source and columns | Domain and availability | Reason for exclusion |
| --- | --- | --- |
| Origination `loan_id`, `pre_harp_loan_id` | Identifiers and refinance links | Keys and linkages only |
| Origination `first_payment_month`, `maturity_month` | Scheduled dates known from the note, conversion, or modification | First payment is a timing check. The model uses the contractual term for maturity information. |
| Origination `msa_code`, `property_state`, `postal_code` | Geographic categories available at origination | Baseline omits geography to limit dependence on location and shifts in vintage composition |
| Origination `first_time_homebuyer`, `channel`, `number_of_borrowers` | Underwriting or delivery attributes | Deferred from the baseline. Borrower-count encoding changed around the 2018 pilot boundary. |
| Origination `original_cltv` | Combined leverage, percent at origination | Baseline uses original LTV as its leverage measure |
| Origination `prepayment_penalty`, `amortization_type`, `interest_only` | Contract flags and amortization category | Constant in the pilot Train population |
| Origination `seller_name`, `super_conforming`, `special_eligibility_program`, `harp` | Acquisition, program and delivery categories | Baseline omits seller grouping and vintage-specific programs |
| Origination `property_valuation_method`, `vantage_score_4` | Valuation category and credit score at origination | Valuation method was mostly missing and VantageScore had no known values in pilot Train |
| Monthly `loan_id`, `reporting_month` | Identifier and reporting-period key | Keys only |
| Monthly `current_actual_upb`, `delinquency_status`, `loan_age`, `remaining_months_to_maturity`, `current_interest_rate`, `current_non_interest_bearing_upb`, `last_paid_installment_month`, `estimated_ltv`, `current_interest_bearing_upb`, `servicer_name` | Balances, status, dates and categories for a reporting period | v1 uses origination inputs. Monthly performance supports cohort eligibility separately. |
| Monthly `defect_settlement_month`, `modification_flag`, `interest_rate_step`, `payment_deferral_flag`, `delinquency_due_to_disaster`, `borrower_assistance_plan`, `mi_cancellation_indicator` | Dated servicing actions and statuses | These can reflect events after the snapshot. |
| Monthly `zero_balance_code`, `zero_balance_month`, `mi_recoveries`, `net_sales_proceeds`, `non_mi_recoveries`, `total_expenses`, `legal_costs`, `maintenance_preservation_costs`, `taxes_and_insurance`, `miscellaneous_expenses`, `actual_loss`, `cumulative_modification_costs`, `zero_balance_removal_upb`, `delinquent_accrued_interest`, `current_period_modification_costs`, `bankruptcy_cramdown_costs` | Exit codes, event dates and dollar amounts observed when reported | Exit and realized loss information can depend on follow-up. |
| Derived outcome or split data, including `label`, `event_month`, `outcome_reason`, follow-up counts, and maturity fields | Targets, observed after the snapshot, and evaluation metadata | The label is stored separately from predictors. |

## Development bundle

`credit-risk build-features` takes the verified validation, snapshot and
temporal split bundles. It accepts Train, Tune and Calibration. Each row
must match exactly one eligible snapshot and one origination from the
verified validation run with first payment at or before the snapshot.

`predictors.parquet` contains only the approved columns. `targets.parquet`
contains the loan ID, snapshot month and label. Both files have the same
physical row order, sorted by snapshot month and then loan ID. Keep the
two files from the same manifest together and read them in file order.
The manifest records the ordered feature names, allowlist and input
hashes, output hashes, and per-feature missing and distinct counts.
